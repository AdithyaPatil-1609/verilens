"""Train the fusion head and calibrate it.

    python -m train.train_head --data train/data/train.jsonl --epochs 300

Each line of the data file is one labelled example:

    {"features": [12 floats], "label": "OUT_OF_CONTEXT", "source": "verite"}

Build that file with  python -m train.make_dataset  (see that script).

Prints, and writes to train/metrics.json, everything you need for the Results
chapter: accuracy, macro-F1, per-class precision and recall, the confusion
matrix, and the calibration error before and after temperature scaling.
"""

import argparse
import json
import random
from pathlib import Path
from typing import List, Tuple

from .features import FEATURE_NAMES, N_FEATURES
from .fusion import LABELS, build, save_head

HERE = Path(__file__).resolve().parent


def load_rows(path: Path) -> Tuple[List[List[float]], List[int]]:
    X, y = [], []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        feats = row["features"]
        if len(feats) != N_FEATURES:
            raise SystemExit(
                f"Row has {len(feats)} features, expected {N_FEATURES}. "
                f"Did you change features.py without rebuilding the dataset?")
        X.append([float(v) for v in feats])
        y.append(LABELS.index(row["label"]))
    return X, y


def split(X, y, val_frac=0.2, test_frac=0.2, seed=13):
    idx = list(range(len(X)))
    random.Random(seed).shuffle(idx)
    n_test = int(len(idx) * test_frac)
    n_val = int(len(idx) * val_frac)
    test, val, train = idx[:n_test], idx[n_test:n_test + n_val], idx[n_test + n_val:]
    pick = lambda ids: ([X[i] for i in ids], [y[i] for i in ids])  # noqa: E731
    return pick(train), pick(val), pick(test)


def ece(probs, labels, bins: int = 10) -> float:
    """Expected Calibration Error. If the model says 0.8, is it right 80% of
    the time? This is the number that tells you whether the confidence score
    on the screen means anything."""
    total, n = 0.0, len(labels)
    if n == 0:
        return 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        chunk = [(p, l) for p, l in zip(probs, labels) if lo < max(p) <= hi]
        if not chunk:
            continue
        acc = sum(1 for p, l in chunk if int(max(range(len(p)), key=lambda i: p[i])) == l) / len(chunk)
        conf = sum(max(p) for p, _ in chunk) / len(chunk)
        total += (len(chunk) / n) * abs(acc - conf)
    return total


def report(probs, labels) -> dict:
    k = len(LABELS)
    preds = [int(max(range(k), key=lambda i: p[i])) for p in probs]
    cm = [[0] * k for _ in range(k)]
    for t, p in zip(labels, preds):
        cm[t][p] += 1

    per_class, f1s = {}, []
    for i, name in enumerate(LABELS):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(k)) - tp
        fn = sum(cm[i]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[name] = {"precision": round(prec, 4), "recall": round(rec, 4),
                           "f1": round(f1, 4), "support": sum(cm[i])}
        f1s.append(f1)

    acc = sum(1 for t, p in zip(labels, preds) if t == p) / len(labels) if labels else 0.0
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "confusion_matrix_labels": LABELS,
        "ece": round(ece(probs, labels), 4),
    }


def fit_temperature(model, Xv, yv) -> float:
    """One scalar, fitted on the validation split only. Standard, cheap, and it
    usually cuts calibration error by more than half."""
    import torch
    logits = model(torch.tensor(Xv, dtype=torch.float32)).detach()
    y = torch.tensor(yv)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=60)
    lossf = torch.nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = lossf(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data" / "train.jsonl"))
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    import torch
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    path = Path(args.data)
    if not path.exists():
        raise SystemExit(f"No dataset at {path}. Run:  python -m train.make_dataset")

    X, y = load_rows(path)
    print(f"{len(X)} examples, {N_FEATURES} features")
    for i, name in enumerate(LABELS):
        print(f"   {name:24s} {y.count(i)}")
    if len(X) < 60:
        print("\nWARNING: fewer than 60 examples. Numbers from this will not be "
              "trustworthy. Get more rows before you quote any of it.\n")

    (Xtr, ytr), (Xv, yv), (Xte, yte) = split(X, y, seed=args.seed)
    model = build(N_FEATURES, args.hidden)

    # class weights, because INSUFFICIENT_EVIDENCE is usually rarer
    counts = [max(ytr.count(i), 1) for i in range(len(LABELS))]
    weights = torch.tensor([len(ytr) / (len(LABELS) * c) for c in counts],
                           dtype=torch.float32)
    lossf = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr)
    Xv_t = torch.tensor(Xv, dtype=torch.float32)
    yv_t = torch.tensor(yv)

    best, best_state, patience = 1e9, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        loss = lossf(model(Xtr_t), ytr_t)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            vloss = float(lossf(model(Xv_t), yv_t))
        if vloss < best - 1e-4:
            best, best_state, patience = vloss, \
                {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 40:
                print(f"early stop at epoch {ep}")
                break
        if ep % 50 == 0:
            print(f"  epoch {ep:4d}   train {float(loss):.4f}   val {vloss:.4f}")

    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    Xte_t = torch.tensor(Xte, dtype=torch.float32)
    with torch.no_grad():
        raw = torch.softmax(model(Xte_t), dim=1).tolist()
    before = report(raw, yte)

    temp = fit_temperature(model, Xv, yv)
    with torch.no_grad():
        cal = torch.softmax(model(Xte_t) / temp, dim=1).tolist()
    after = report(cal, yte)

    print("\n--- test set ---")
    print(f"accuracy  {after['accuracy']:.4f}")
    print(f"macro-F1  {after['macro_f1']:.4f}")
    print(f"ECE       {before['ece']:.4f}  ->  {after['ece']:.4f}   (T = {temp:.3f})")
    print("\nper class:")
    for name, m in after["per_class"].items():
        print(f"  {name:24s} P {m['precision']:.3f}  R {m['recall']:.3f}  "
              f"F1 {m['f1']:.3f}  n={m['support']}")
    print("\nconfusion matrix (rows = true, cols = predicted):")
    print("  " + "  ".join(f"{l[:12]:>12s}" for l in LABELS))
    for i, row in enumerate(after["confusion_matrix"]):
        print(f"{LABELS[i][:12]:>12s}  " + "  ".join(f"{v:>12d}" for v in row))

    metrics = {"n_examples": len(X), "n_test": len(yte), "temperature": temp,
               "before_calibration": before, "after_calibration": after,
               "features": FEATURE_NAMES}
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2))
    save_head(model, temp, args.hidden, metrics)
    print(f"\nsaved {HERE / 'fusion_head.pt'}")
    print(f"saved {HERE / 'metrics.json'}   <- paste these numbers into your report")


if __name__ == "__main__":
    main()
