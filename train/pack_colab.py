"""Pack a small, class-balanced slice of Fakeddit for Google Colab.

Why this exists. The full download is 12,974 images and 308 MB. Colab's free
T4 cannot chew through that in one session, and uploading 308 MB to Drive is
slow. So we take a balanced slice - equal numbers of IN_CONTEXT and
OUT_OF_CONTEXT - and zip it with a jsonl that uses BARE FILE NAMES, not the
absolute /Users/adithyapatil/... paths that only exist on this MacBook.

    python3 -m train.pack_colab --rows 3000

Produces  train/data/verilens_colab.zip  (roughly 70-80 MB for 3000 rows).
Upload that one file to Google Drive and the notebook does the rest.

Balance matters here. The raw download is 9,284 IN_CONTEXT against 3,690
OUT_OF_CONTEXT. Train on that as-is and the model learns it can score 72% by
answering MATCHES every single time, which is not a detector, it is a stuck
needle. A 50/50 slice removes that shortcut, and it means accuracy is readable
at face value: 50% is chance, anything above it is learning.
"""

import argparse
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ["IN_CONTEXT", "OUT_OF_CONTEXT"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "data" / "fakeddit.jsonl")
    ap.add_argument("--rows", type=int, default=3000,
                    help="total rows in the slice, split evenly across classes")
    ap.add_argument("--out", type=Path, default=HERE / "data" / "verilens_colab.zip")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    if not args.data.exists():
        raise SystemExit(
            f"No data at {args.data}.\n"
            "Run:  python3 -m train.fakeddit --rows 20000 --images")

    # keep only rows whose image really downloaded
    by_label = {k: [] for k in LABELS}
    missing = 0
    for line in args.data.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("label") not in by_label:
            continue
        p = r.get("image_path")
        if not p or not Path(p).exists():
            missing += 1
            continue
        by_label[r["label"]].append(r)

    print(f"on disk: " + "  ".join(f"{k} {len(v)}" for k, v in by_label.items()))
    if missing:
        print(f"         ({missing} rows skipped - image file not found)")

    per = args.rows // len(LABELS)
    cap = min(len(v) for v in by_label.values())
    if per > cap:
        print(f"\nonly {cap} rows available in the smaller class, "
              f"so taking {cap} of each ({cap * len(LABELS)} total)")
        per = cap
    if per < 25:
        raise SystemExit("Not enough usable rows. Re-run train.fakeddit with more --rows.")

    rng = random.Random(args.seed)
    picked = []
    for lab in LABELS:
        picked += rng.sample(by_label[lab], per)
    rng.shuffle(picked)

    print(f"\npacking {len(picked)} rows: " +
          "  ".join(f"{k} {v}" for k, v in Counter(r["label"] for r in picked).items()))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines, total_bytes = [], 0
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED) as z:
        # ZIP_STORED, not DEFLATE: jpgs are already compressed, so deflating
        # them costs minutes of CPU and saves almost nothing.
        for i, r in enumerate(picked, 1):
            src = Path(r["image_path"])
            name = src.name
            z.write(src, f"images/{name}")
            total_bytes += src.stat().st_size
            lines.append(json.dumps({
                "id": r.get("id"),
                "caption": r.get("caption"),
                "label": r["label"],
                "image_path": name,          # bare name - rebased on Colab
                "dataset": "fakeddit",
            }, ensure_ascii=False))
            if i % 500 == 0:
                print(f"  {i}/{len(picked)}")
        z.writestr("fakeddit_colab.jsonl", "\n".join(lines) + "\n")

    size = args.out.stat().st_size / 1e6
    print(f"\nwrote {args.out}  ({size:.0f} MB, {len(picked)} images)")
    print("\nNext:")
    print("  1. Upload that ONE file to Google Drive (top level of My Drive)")
    print("  2. Open notebooks/verilens_lora_colab.ipynb in Colab")
    print("  3. Runtime > Change runtime type > T4 GPU, then Run all")


if __name__ == "__main__":
    main()
