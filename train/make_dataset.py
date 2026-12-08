"""Build the training file for the fusion head.

Three modes, and you should understand the difference before you quote any
number from them.

  --mode live       Runs the REAL pipeline over your images and writes real
                    feature rows. This is the only mode whose test numbers you
                    may put in the report as results. Costs one reverse image
                    search per image, so it is limited by your SerpAPI quota.

  --mode distil     Qwen labels images you have not labelled by hand, and those
                    labels become training targets. This is knowledge
                    distillation: a big model teaching a small one. Legitimate
                    and citable, but the labels are Qwen's opinion, not ground
                    truth, so never use distilled rows as your TEST set.

  --mode bootstrap  Generates synthetic feature rows from the patterns the
                    system is meant to learn. Use it ONLY to check that
                    training runs end to end before your real data arrives.
                    Numbers from bootstrap data are meaningless. The script
                    marks every such row with "source": "bootstrap" so you can
                    filter them out, and train_head.py prints a warning.

Typical Wednesday:
    python -m train.make_dataset --mode bootstrap -n 600      # 10 seconds
    python -m train.train_head                                # check it runs
    python -m train.make_dataset --mode live --images data/images --out train/data/live.jsonl
    python -m train.train_head --data train/data/live.jsonl   # the real run
"""

import argparse
import asyncio
import json
import random
from pathlib import Path
from typing import List, Optional

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)

LABELS = ["IN_CONTEXT", "OUT_OF_CONTEXT", "INSUFFICIENT_EVIDENCE"]


# ------------------------------------------------------------------ bootstrap
def bootstrap(n: int, seed: int = 7) -> List[dict]:
    """Synthetic rows that encode the three situations the head must separate.
    Noise is deliberately heavy so the head cannot learn a crisp rule that real
    data would never reproduce."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        kind = rng.choices(LABELS, weights=[0.38, 0.42, 0.20])[0]

        if kind == "OUT_OF_CONTEXT":
            # old photo, trusted old source, caption claims it is happening now
            age = rng.uniform(0.25, 1.0)
            recent = 1.0 if rng.random() < 0.80 else 0.0
            cred_max = rng.uniform(0.60, 1.0)
            cred_e = rng.uniform(0.55, 1.0)
            sim_max = rng.uniform(0.25, 0.70)
            dated = 1.0
            cos = rng.uniform(0.10, 0.55)
        elif kind == "IN_CONTEXT":
            age = rng.uniform(0.0, 0.12)
            recent = 1.0 if rng.random() < 0.55 else 0.0
            cred_max = rng.uniform(0.55, 1.0)
            cred_e = rng.uniform(0.50, 1.0)
            sim_max = rng.uniform(0.55, 0.98)
            dated = 1.0
            cos = rng.uniform(0.50, 0.95)
        else:
            age = rng.uniform(0.0, 0.6)
            recent = float(rng.random() < 0.5)
            cred_max = rng.uniform(0.0, 0.50)
            cred_e = 0.0
            sim_max = rng.uniform(0.0, 0.45)
            dated = 0.0
            cos = rng.uniform(0.0, 0.6)

        n_ev = rng.uniform(0.0, 0.3) if kind == "INSUFFICIENT_EVIDENCE" else rng.uniform(0.3, 1.0)
        n_cr = 0.0 if kind == "INSUFFICIENT_EVIDENCE" else rng.uniform(0.2, 1.0)
        sim_mean = max(0.0, sim_max - rng.uniform(0.05, 0.3))
        jit = lambda v: max(0.0, min(1.0, v + rng.gauss(0, 0.06)))  # noqa: E731

        rows.append({
            "features": [
                jit(cos), jit(sim_max), jit(sim_mean),
                jit(max(0.0, sim_max - sim_mean)),
                jit(cred_max), jit(cred_e), jit(n_ev), jit(n_cr),
                dated, jit(age), recent, jit(age) * recent,
            ],
            "label": kind,
            "source": "bootstrap",
        })
    return rows


# ----------------------------------------------------------------- live/distil
async def _row_for_image(path: Path, label: Optional[str], public_base: str) -> Optional[dict]:
    """Run the real pipeline far enough to get features, then take the label
    either from your annotation file (live) or from Qwen (distil)."""
    import sys
    sys.path.insert(0, str(HERE.parent))
    from app import evidence as ev, textmodel, vision
    from train.features import extract

    data = path.read_bytes()
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    try:
        read = await vision.read_image(data, mime)
    except Exception as exc:                 # noqa: BLE001
        print(f"  ! {path.name}: read failed ({type(exc).__name__})")
        return None

    image_url = f"{public_base.rstrip('/')}/{path.name}" if public_base else None
    items, _ = await ev.search(image_url, read.caption_text)
    if items:
        sims = textmodel.similarities(read.caption_text or read.claimed_event,
                                      [e.title or e.snippet for e in items])
        for e, s in zip(items, sims):
            e.similarity = float(s)
    items = ev.rank(items)
    earliest = ev.earliest_credible(items)

    cos = textmodel.similarities(read.caption_text or "", [read.scene or ""])
    feats = extract(read, items, earliest, cos[0] if cos else 0.0)

    if label is None:                        # distillation: ask Qwen
        try:
            j = await vision.judge(read, items)
            label = j["verdict"]
        except Exception:                    # noqa: BLE001
            return None

    return {"features": feats, "label": label,
            "source": "live" if label else "distil", "image": path.name}


async def from_images(folder: Path, labels_file: Optional[Path],
                      public_base: str, distil: bool) -> List[dict]:
    labels = {}
    if labels_file and labels_file.exists():
        for line in labels_file.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                labels[d["image"]] = d["label"]

    images = sorted(p for p in folder.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    print(f"{len(images)} images in {folder}")

    rows = []
    for i, p in enumerate(images, 1):
        lab = labels.get(p.name)
        if lab is None and not distil:
            print(f"  - {p.name}: no label, skipped (use --mode distil to let Qwen label it)")
            continue
        row = await _row_for_image(p, lab, public_base)
        if row:
            rows.append(row)
            print(f"  [{i}/{len(images)}] {p.name} -> {row['label']}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bootstrap", "live", "distil"], default="bootstrap")
    ap.add_argument("-n", type=int, default=600, help="rows, bootstrap mode only")
    ap.add_argument("--images", type=Path, help="folder of screenshots")
    ap.add_argument("--labels", type=Path,
                    help='JSONL: {"image": "a.jpg", "label": "OUT_OF_CONTEXT"}')
    ap.add_argument("--public-base", default="",
                    help="public URL the images are served at, for the search API")
    ap.add_argument("--out", type=Path, default=DATA / "train.jsonl")
    args = ap.parse_args()

    if args.mode == "bootstrap":
        rows = bootstrap(args.n)
        print("\n*** BOOTSTRAP DATA - synthetic. Use it to check that training "
              "runs, never to report a result. ***\n")
    else:
        if not args.images or not args.images.is_dir():
            raise SystemExit("--images <folder> is required for live/distil mode")
        rows = asyncio.run(from_images(args.images, args.labels,
                                       args.public_base, args.mode == "distil"))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    counts = {l: sum(1 for r in rows if r["label"] == l) for l in LABELS}
    print(f"\nwrote {len(rows)} rows to {args.out}")
    for k, v in counts.items():
        print(f"   {k:24s} {v}")


if __name__ == "__main__":
    main()
