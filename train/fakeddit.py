"""Fakeddit - the large public dataset we train on.

  Nakamura, Levy and Wang (2020), "r/Fakeddit: A New Multimodal Benchmark
  Dataset for Fine-grained Fake News Detection", LREC 2020.
  1,063,106 samples, text + image, 2-way / 3-way / 6-way labels.
  https://github.com/entitize/Fakeddit

Why this one and not NewsCLIPpings: NewsCLIPpings needs the VisualNews image
corpus, which is 100+ GB behind a signed request form. Fakeddit's metadata is a
plain TSV and the images come from ordinary URLs, so a laptop can fetch a
working subset overnight. That is the whole reason it is possible to train
anything this week.

Fakeddit's 6-way labels, and how we map them:

    0  true                      -> IN_CONTEXT
    1  satire / parody           -> dropped (not our problem)
    2  misleading content        -> OUT_OF_CONTEXT
    3  imposter content          -> dropped (that is impersonation)
    4  false connection          -> OUT_OF_CONTEXT   <- our exact problem:
                                     the image does not support the text
    5  manipulated content       -> dropped (the pixels were edited; our
                                     project is about UNedited photos)

Label 4, "false connection", is literally the definition of out-of-context
misinformation, so it is the class this project cares about most. Say that if
she asks why you dropped three of the six classes - dropping them is a
deliberate decision, not laziness.

    python3 -m train.fakeddit --rows 20000              # metadata only, fast
    python3 -m train.fakeddit --rows 20000 --images     # also fetch images
"""

import argparse
import csv
import io
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RAW = DATA / "raw"
IMG_DIR = DATA / "fakeddit_images"

# v2.0 release, mirrored on the authors' GitHub
BASE = "https://raw.githubusercontent.com/entitize/Fakeddit/master"
SPLITS = ["train", "validate", "test"]

# Occasionally-working direct mirrors. Tried only after the local search.
MIRRORS = {
    "train": [
        "https://huggingface.co/datasets/Tevatron/fakeddit/resolve/main/multimodal_train.tsv",
    ],
    "validate": [
        "https://huggingface.co/datasets/Tevatron/fakeddit/resolve/main/multimodal_validate.tsv",
    ],
    "test": [
        "https://huggingface.co/datasets/Tevatron/fakeddit/resolve/main/multimodal_test_public.tsv",
    ],
}

SIX_WAY = {
    "0": ("IN_CONTEXT", "true"),
    "2": ("OUT_OF_CONTEXT", "misleading content"),
    "4": ("OUT_OF_CONTEXT", "false connection"),
}
DROPPED = {"1": "satire", "3": "imposter", "5": "manipulated"}


def fetch_tsv(split: str) -> Optional[Path]:
    """Find the TSV locally, or try the few direct mirrors that sometimes work.

    The authors distribute Fakeddit through a Google Drive link, which cannot be
    scripted reliably, so the normal path is: you download the file once by hand
    and this function finds it. It looks in train/data/raw and in ~/Downloads.
    """
    import httpx
    RAW.mkdir(parents=True, exist_ok=True)
    target = RAW / f"fakeddit_{split}.tsv"

    if target.exists() and target.stat().st_size > 100_000:
        print(f"  using {target.name} ({target.stat().st_size // (1 << 20)} MB)")
        return target

    # the names the authors ship, in the places people actually save them
    wanted = [f"multimodal_{split}.tsv",
              f"multimodal_{split}_public.tsv",
              f"all_{split}.tsv"]
    roots = [RAW, DATA, HERE.parent, Path.home() / "Downloads",
             Path.home() / "Desktop"]
    # Google Drive hands you a zip that unpacks into its own folder, so look
    # one level down as well (e.g. ~/Downloads/multimodal_only_samples/).
    search_dirs = []
    for d in roots:
        search_dirs.append(d)
        if d.is_dir():
            try:
                search_dirs += [c for c in d.iterdir() if c.is_dir()
                                and not c.name.startswith(".")]
            except PermissionError:
                pass

    for d in search_dirs:
        for name in wanted:
            cand = d / name
            if cand.exists() and cand.stat().st_size > 100_000:
                print(f"  found {cand}")
                target.write_bytes(cand.read_bytes())
                print(f"  copied to {target} ({target.stat().st_size // (1 << 20)} MB)")
                return target

    for url in MIRRORS.get(split, []):
        try:
            print(f"  trying {url[:88]} ...")
            with httpx.stream("GET", url, timeout=240, follow_redirects=True) as r:
                if r.status_code != 200:
                    print(f"    HTTP {r.status_code}")
                    continue
                with target.open("wb") as f:
                    got = 0
                    for chunk in r.iter_bytes(1 << 16):
                        f.write(chunk)
                        got += len(chunk)
                        if got % (10 << 20) < (1 << 16):
                            print(f"    {got // (1 << 20)} MB")
            if target.stat().st_size > 100_000:
                print(f"    saved ({target.stat().st_size // (1 << 20)} MB)")
                return target
            target.unlink(missing_ok=True)
        except Exception as exc:
            print(f"    failed: {type(exc).__name__}")

    print(f"""
--------------------------------------------------------------------
  DOWNLOAD IT ONCE BY HAND - takes two minutes
--------------------------------------------------------------------
  1. Open      https://github.com/entitize/Fakeddit
  2. In the README, click the link that says
       "Download the v2.0 dataset from here"
     It opens a Google Drive folder.
  3. Download  multimodal_{split}.tsv     (about 250 MB)
  4. Leave it in your Downloads folder - this script looks there -
     or move it to:
       {RAW}
  5. Run this command again.

  You only ever do this once.
--------------------------------------------------------------------""")
    return None


def read_rows(path: Path, limit: int, seed: int = 13) -> List[Dict]:
    """Reads the TSV, keeps the three classes we use, and balances them so the
    model cannot score well by always guessing the commonest answer."""
    csv.field_size_limit(10_000_000)
    buckets: Dict[str, List[Dict]] = {"IN_CONTEXT": [], "OUT_OF_CONTEXT": []}
    dropped = 0

    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
            raw = (r.get("6_way_label") or "").strip()
            if raw in DROPPED:
                dropped += 1
                continue
            m = SIX_WAY.get(raw)
            if not m:
                continue
            label, sub = m
            title = (r.get("clean_title") or r.get("title") or "").strip()
            url = (r.get("image_url") or "").strip()
            if not title or not url.startswith("http"):
                continue
            buckets[label].append({
                "id": r.get("id") or f"fk{i}",
                "caption": title,
                "image_url": url,
                "label": label,
                "fakeddit_subtype": sub,
                "dataset": "fakeddit",
            })

    per = max(1, limit // 2)
    rng = random.Random(seed)
    out: List[Dict] = []
    for label, rows in buckets.items():
        rng.shuffle(rows)
        out.extend(rows[:per])
        print(f"  {label:<18} {len(rows):>7} available, taking {min(per, len(rows))}")
    print(f"  dropped {dropped} rows (satire, imposter, manipulated)")
    rng.shuffle(out)
    return out


def download_images(rows: List[Dict], workers: int = 16) -> int:
    """Fetches the images. Slow and lossy - plenty of Reddit links are dead by
    now - so the rows that fail are simply marked and skipped later."""
    import concurrent.futures as cf
    import httpx
    from PIL import Image

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0

    def one(row: Dict) -> bool:
        dest = IMG_DIR / f"{row['id']}.jpg"
        if dest.exists() and dest.stat().st_size > 2000:
            row["image_path"] = str(dest)
            return True
        try:
            r = httpx.get(row["image_url"], timeout=20, follow_redirects=True)
            if r.status_code != 200 or len(r.content) < 2000:
                return False
            im = Image.open(io.BytesIO(r.content)).convert("RGB")
            im.thumbnail((768, 768))
            im.save(dest, "JPEG", quality=88)
            row["image_path"] = str(dest)
            return True
        except Exception:                    # noqa: BLE001
            return False

    print(f"\nfetching {len(rows)} images with {workers} workers ...")
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, good in enumerate(ex.map(one, rows), 1):
            ok += bool(good)
            if i % 250 == 0:
                print(f"  {i}/{len(rows)}   {ok} ok")
    print(f"  done: {ok}/{len(rows)} images saved")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=20000,
                    help="how many rows to keep, balanced across classes")
    ap.add_argument("--split", default="train", choices=SPLITS)
    ap.add_argument("--images", action="store_true",
                    help="also download the images (slow; needed for Qwen training)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=DATA / "fakeddit.jsonl")
    args = ap.parse_args()

    print(f"\nFakeddit - {args.split} split\n" + "-" * 60)
    tsv = fetch_tsv(args.split)
    if tsv is None:
        raise SystemExit(
            "\nAutomatic download failed.\n"
            "Get the TSV files by hand from https://github.com/entitize/Fakeddit\n"
            f"and put multimodal_{args.split}.tsv in {RAW}\n")

    rows = read_rows(tsv, args.rows)
    if args.images:
        got = download_images(rows, args.workers)
        rows = [r for r in rows if r.get("image_path")]
        print(f"keeping the {got} rows whose image downloaded")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    print(f"\n{len(rows)} rows -> {args.out}")
    for k, v in sorted(counts.items()):
        print(f"   {k:<18} {v}")

    print("\nCite it as:")
    print("  Nakamura, K., Levy, S. and Wang, W.Y. (2020). r/Fakeddit: A New")
    print("  Multimodal Benchmark Dataset for Fine-grained Fake News Detection.")
    print("  LREC 2020, pp. 6149-6157.")
    print("\nNext:")
    print("  text-only model :  python3 -m train.finetune_muril --data", args.out)
    if args.images:
        print("  Qwen fine-tune  :  python3 -m train.lora_qwen --data", args.out)


if __name__ == "__main__":
    main()
