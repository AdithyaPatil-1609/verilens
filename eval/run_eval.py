"""Run the whole pipeline over a folder of labelled screenshots and print the
results table.

    python -m eval.run_eval --images data/images --labels data/labels.jsonl \
                            --public-base https://YOUR.ngrok.app/uploads

labels.jsonl, one per line:
    {"image": "flood1.jpg", "label": "OUT_OF_CONTEXT"}

Writes eval/results.json and prints a table you can paste straight into the
report. Every call costs one reverse image search, so check your SerpAPI quota
before running this on a hundred images.

It also scores the two cheap baselines on the same images, so the comparison in
your report is like for like:

    B0  always answer OUT_OF_CONTEXT     - the floor
    B1  similarity only, no evidence     - the honest bar
    B5  the full VeriLens pipeline
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import evidence as ev, pipeline, textmodel, vision   # noqa: E402

LABELS = ["IN_CONTEXT", "OUT_OF_CONTEXT", "INSUFFICIENT_EVIDENCE"]
HERE = Path(__file__).resolve().parent


def score(preds: List[str], golds: List[str]) -> Dict:
    k = len(LABELS)
    cm = [[0] * k for _ in range(k)]
    for g, p in zip(golds, preds):
        cm[LABELS.index(g)][LABELS.index(p)] += 1

    per, f1s = {}, []
    for i, name in enumerate(LABELS):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(k)) - tp
        fn = sum(cm[i]) - tp
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        if sum(cm[i]):
            f1s.append(f1)
        per[name] = {"precision": round(pr, 4), "recall": round(rc, 4),
                     "f1": round(f1, 4), "support": sum(cm[i])}

    acc = sum(1 for g, p in zip(golds, preds) if g == p) / len(golds) if golds else 0.0
    return {"accuracy": round(acc, 4),
            "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
            "per_class": per, "confusion_matrix": cm}


def retrieval_scores(rows: List[Dict]) -> Dict:
    """Scored separately from classification, so a bad number can be traced to
    the stage that caused it."""
    withev = [r for r in rows if r["n_evidence"] > 0]
    dated = [r for r in rows if r["has_earliest"]]
    return {
        "images_with_any_evidence": len(withev),
        "images_with_dated_trusted_source": len(dated),
        "recall_any": round(len(withev) / len(rows), 4) if rows else 0.0,
        "recall_trusted": round(len(dated) / len(rows), 4) if rows else 0.0,
        "mean_evidence_per_image": round(
            sum(r["n_evidence"] for r in rows) / len(rows), 2) if rows else 0.0,
    }


async def run_one(path: Path, public_base: str) -> Dict:
    data = path.read_bytes()
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    url = f"{public_base.rstrip('/')}/{path.name}" if public_base else None

    t0 = time.perf_counter()
    result = await pipeline.verify(data, mime, url, force_live=True)
    elapsed = time.perf_counter() - t0

    # baseline B1: similarity only, no evidence, no model reasoning.
    # If the caption matches the best page title closely, call it in-context.
    sim = max((e.similarity for e in result.evidence), default=0.0)
    b1 = "IN_CONTEXT" if sim >= 0.5 else "OUT_OF_CONTEXT"

    return {
        "image": path.name,
        "pred": result.verdict,
        "b1": b1,
        "confidence": result.confidence,
        "n_evidence": len(result.evidence),
        "has_earliest": result.earliest is not None,
        "best_similarity": round(sim, 4),
        "language": result.read.language_code if result.read else None,
        "seconds": round(elapsed, 2),
        "degraded": result.degraded,
    }


async def main_async(args) -> None:
    labels: Dict[str, str] = {}
    for line in args.labels.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            labels[d["image"]] = d["label"]

    images = sorted(p for p in args.images.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
                    and p.name in labels)
    if not images:
        raise SystemExit("No labelled images found. Check --images and --labels.")

    print(f"{len(images)} labelled images\n")
    rows = []
    for i, p in enumerate(images, 1):
        try:
            r = await run_one(p, args.public_base)
        except Exception as exc:             # noqa: BLE001
            print(f"  [{i}/{len(images)}] {p.name}  ERROR {type(exc).__name__}")
            continue
        r["gold"] = labels[p.name]
        rows.append(r)
        ok = "ok " if r["pred"] == r["gold"] else "MISS"
        print(f"  [{i}/{len(images)}] {ok} {p.name:<28} "
              f"pred={r['pred']:<22} gold={r['gold']:<22} {r['seconds']}s")

    if not rows:
        raise SystemExit("Nothing ran successfully.")

    golds = [r["gold"] for r in rows]
    full = score([r["pred"] for r in rows], golds)
    b1 = score([r["b1"] for r in rows], golds)
    b0 = score(["OUT_OF_CONTEXT"] * len(rows), golds)
    ret = retrieval_scores(rows)
    times = sorted(r["seconds"] for r in rows)
    p95 = times[min(int(len(times) * 0.95), len(times) - 1)]

    print("\n" + "=" * 70)
    print("RESULTS  (paste this into the report)")
    print("=" * 70)
    print(f"\nimages scored: {len(rows)}\n")
    print(f"{'method':<42}{'accuracy':>10}{'macro-F1':>12}")
    print("-" * 64)
    print(f"{'B0  always say OUT_OF_CONTEXT':<42}{b0['accuracy']:>10.4f}{b0['macro_f1']:>12.4f}")
    print(f"{'B1  similarity only, no evidence':<42}{b1['accuracy']:>10.4f}{b1['macro_f1']:>12.4f}")
    print(f"{'B5  VeriLens, full pipeline':<42}{full['accuracy']:>10.4f}{full['macro_f1']:>12.4f}")

    delta = full["macro_f1"] - b1["macro_f1"]
    print(f"\nVeriLens minus the simple similarity check: {delta:+.4f} macro-F1")
    if delta <= 0:
        print("  -> The simple check matched or beat us. Report this honestly.")
        print("     Recent journal work predicts exactly this, and your")
        print("     explanation layer and Indic test set still stand on their own.")
    else:
        print("  -> The evidence step is doing real work. This is your headline.")

    print("\nper class (full pipeline):")
    for n, m in full["per_class"].items():
        if m["support"]:
            print(f"  {n:<24} P {m['precision']:.3f}  R {m['recall']:.3f}  "
                  f"F1 {m['f1']:.3f}  n={m['support']}")

    print("\nconfusion matrix (rows = true, cols = predicted):")
    short = [l[:10] for l in LABELS]
    print(f"{'':<12}" + "".join(f"{s:>12}" for s in short))
    for i, row in enumerate(full["confusion_matrix"]):
        print(f"{short[i]:<12}" + "".join(f"{v:>12}" for v in row))

    print("\nretrieval, scored on its own:")
    for k, v in ret.items():
        print(f"  {k:<36} {v}")
    print(f"\nspeed: median {times[len(times)//2]:.2f}s   p95 {p95:.2f}s")

    out = {"n": len(rows), "full_pipeline": full, "baseline_b1_similarity": b1,
           "baseline_b0_majority": b0, "retrieval": ret,
           "latency": {"median_s": times[len(times) // 2], "p95_s": p95},
           "rows": rows}
    (HERE / "results.json").write_text(json.dumps(out, indent=2))
    print(f"\nsaved {HERE / 'results.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--public-base", default="",
                    help="public URL your images are served at (ngrok)")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
