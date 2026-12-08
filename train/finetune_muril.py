"""Fine-tune MuRIL on captions.

This is a genuine fine-tune: every weight in MuRIL is updated, not just a head.
It is the second trained model in the project, and it is also the honest
BASELINE that proves the rest of the system earns its keep.

What it learns: from the caption text ALONE, does this read like a caption that
has been attached to a recycled photo? No image, no internet search.

Why that matters at your review. If this text-only model scores nearly as well
as the full pipeline, then the photo search is not contributing and you should
say so. If the full pipeline clearly beats it, you have shown that the evidence
step is doing real work. Either way you have a defensible result, which is why
this script exists.

    python -m train.finetune_muril --data train/data/verite.jsonl --epochs 3

On a free Colab T4 this is roughly 10-20 minutes for 1,000 rows. On CPU it is
slow but will finish; use --max-rows 400 if you are only checking it runs.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
LABELS = ["IN_CONTEXT", "OUT_OF_CONTEXT", "INSUFFICIENT_EVIDENCE"]
OUT_DIR = HERE / "muril_caption_clf"


def load(path: Path, max_rows: int = 0) -> Tuple[List[str], List[int]]:
    texts, labels = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cap = (r.get("caption") or "").strip()
        lab = r.get("label")
        if not cap or lab not in LABELS:
            continue
        texts.append(cap)
        labels.append(LABELS.index(lab))
    if max_rows and len(texts) > max_rows:
        idx = random.Random(13).sample(range(len(texts)), max_rows)
        texts = [texts[i] for i in idx]
        labels = [labels[i] for i in idx]
    return texts, labels


def split(texts, labels, val=0.15, test=0.15, seed=13):
    idx = list(range(len(texts)))
    random.Random(seed).shuffle(idx)
    nt, nv = int(len(idx) * test), int(len(idx) * val)
    parts = (idx[nt + nv:], idx[nt:nt + nv], idx[:nt])
    return [([texts[i] for i in p], [labels[i] for i in p]) for p in parts]


def metrics(preds: List[int], golds: List[int]) -> Dict:
    k = len(LABELS)
    cm = [[0] * k for _ in range(k)]
    for g, p in zip(golds, preds):
        cm[g][p] += 1
    per, f1s = {}, []
    for i, name in enumerate(LABELS):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(k)) - tp
        fn = sum(cm[i]) - tp
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        if sum(cm[i]):                       # only score classes that appear
            f1s.append(f1)
        per[name] = {"precision": round(pr, 4), "recall": round(rc, 4),
                     "f1": round(f1, 4), "support": sum(cm[i])}
    acc = sum(1 for g, p in zip(golds, preds) if g == p) / len(golds) if golds else 0.0
    return {"accuracy": round(acc, 4),
            "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
            "per_class": per, "confusion_matrix": cm,
            "confusion_matrix_labels": LABELS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "data" / "verite.jsonl")
    ap.add_argument("--model", default="google/muril-base-cased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    if not args.data.exists():
        raise SystemExit(
            f"No data at {args.data}.\nRun:  python -m train.datasets --dataset verite")

    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
    except ImportError as exc:
        raise SystemExit(
            f"Missing {exc.name}. Install with:  pip install torch transformers\n"
            "If torch will not install, skip this script - the fusion head in "
            "train_head.py does not need it and the app runs without it.")

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    texts, labels = load(args.data, args.max_rows)
    if len(texts) < 40:
        raise SystemExit(f"Only {len(texts)} usable rows. Need at least 40.")

    present = sorted({LABELS[i] for i in labels})
    print(f"{len(texts)} captions, classes present: {', '.join(present)}")
    for i, n in enumerate(LABELS):
        c = labels.count(i)
        if c:
            print(f"   {n:24s} {c}")

    (Xtr, ytr), (Xv, yv), (Xte, yte) = split(texts, labels, seed=args.seed)
    print(f"train {len(Xtr)}  val {len(Xv)}  test {len(Xte)}")

    # Apple Silicon exposes its GPU as "mps", not "cuda". Checking only for
    # cuda is what sends a MacBook down the slow CPU path for no reason.
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"device: {device}")
    if device == "mps":
        print("  (Apple Silicon GPU - roughly 3-4x faster than CPU here)")
    if device == "cpu":
        print("  (no GPU - this will be slow. Colab: Runtime > Change runtime type > T4)")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS)).to(device)

    def batches(X, y, shuffle=False):
        enc = tok(X, truncation=True, padding="max_length",
                  max_length=args.max_len, return_tensors="pt")
        ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(y))
        return DataLoader(ds, batch_size=args.batch, shuffle=shuffle)

    train_dl, val_dl, test_dl = (batches(Xtr, ytr, True),
                                 batches(Xv, yv), batches(Xte, yte))

    counts = [max(ytr.count(i), 1) for i in range(len(LABELS))]
    w = torch.tensor([len(ytr) / (len(LABELS) * c) for c in counts],
                     dtype=torch.float32).to(device)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = max(1, len(train_dl) * args.epochs)
    sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, steps)

    def evaluate(dl):
        model.eval()
        preds, golds = [], []
        with torch.no_grad():
            for ids, mask, y in dl:
                out = model(input_ids=ids.to(device),
                            attention_mask=mask.to(device)).logits
                preds += out.argmax(1).cpu().tolist()
                golds += y.tolist()
        return preds, golds

    best, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for i, (ids, mask, y) in enumerate(train_dl, 1):
            opt.zero_grad()
            out = model(input_ids=ids.to(device),
                        attention_mask=mask.to(device)).logits
            loss = lossf(out, y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss.detach())
            if i % 20 == 0:
                print(f"  epoch {ep} step {i}/{len(train_dl)} loss {total/i:.4f}")

        vm = metrics(*evaluate(val_dl))
        print(f"epoch {ep}: train loss {total/len(train_dl):.4f}  "
              f"val acc {vm['accuracy']:.4f}  val macro-F1 {vm['macro_f1']:.4f}")
        if vm["macro_f1"] > best:
            best = vm["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)

    tm = metrics(*evaluate(test_dl))
    print("\n--- test set (MuRIL, caption text only) ---")
    print(f"accuracy  {tm['accuracy']:.4f}")
    print(f"macro-F1  {tm['macro_f1']:.4f}")
    for n, m in tm["per_class"].items():
        if m["support"]:
            print(f"  {n:24s} P {m['precision']:.3f}  R {m['recall']:.3f}  "
                  f"F1 {m['f1']:.3f}  n={m['support']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    (HERE / "muril_metrics.json").write_text(json.dumps({
        "model": args.model, "epochs": args.epochs, "n_rows": len(texts),
        "test": tm, "note": "caption text only - this is the text-only baseline",
    }, indent=2))

    print(f"\nsaved model   {OUT_DIR}")
    print(f"saved metrics {HERE / 'muril_metrics.json'}")
    print("\nThis is your TEXT-ONLY baseline row in the results table. "
          "The full pipeline should beat it; if it does not, say so honestly.")


if __name__ == "__main__":
    main()
