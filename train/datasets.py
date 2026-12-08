"""Dataset preparation.

Honest note before you run anything here, because your guide will ask:

  VERITE          ~1,000 items.  Small, hand-checked, downloads in minutes.
                  This is the one we actually use. It is also the hardest and
                  most respected out-of-context benchmark, precisely because it
                  is built to defeat models that only measure image-text
                  similarity.

  NewsCLIPpings   ~988,000 pairs. Needs the VisualNews image corpus, which is
                  well over 100 GB and requires a signed request. NOT usable on
                  our timeline. We cite it in the survey; we do not train on it.

  COSMOS          ~200,000 items with images, roughly 30 GB. Possible if you
                  have the disk and a day of download. Supported here behind
                  --dataset cosmos if you get the archive yourself.

  MMIFND          28,085 Indic items. Distribution is by request to the
                  authors. Supported here if you place the CSV yourself.

  Indic-OOC-50    Ours. The screenshots you collect. This is the only set that
                  tests the real input: a screenshot in an Indian language.

Usage:
    python -m train.datasets --dataset verite --out train/data/verite.jsonl
    python -m train.datasets --list
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RAW = DATA / "raw"

# VERITE now lives on Zenodo as a zip; the GitHub copy is under /VERITE and is
# named VERITE_articles.csv. We try the zip first, then the raw files.
VERITE_ZIP_URL = "https://zenodo.org/records/10474450/files/VERITE.zip?download=1"
VERITE_CSV_URLS = [
    "https://raw.githubusercontent.com/stevejpapad/image-text-verification/main/VERITE/VERITE.csv",
    "https://raw.githubusercontent.com/stevejpapad/image-text-verification/main/VERITE/VERITE_articles.csv",
    "https://raw.githubusercontent.com/stevejpapad/image-text-verification/master/VERITE/VERITE.csv",
]

REGISTRY = {
    "verite": {
        "name": "VERITE",
        "size": "~1,000 items",
        "status": "downloads automatically",
        "why": "hand-checked OOC benchmark, built to defeat similarity-only models",
    },
    "newsclippings": {
        "name": "NewsCLIPpings",
        "size": "~988,000 pairs",
        "status": "NOT usable here - needs VisualNews, 100+ GB, signed request",
        "why": "cited in the survey only",
    },
    "cosmos": {
        "name": "COSMOS",
        "size": "~200,000 items, ~30 GB",
        "status": "supported if you download the archive yourself",
        "why": "second benchmark if you have the disk space",
    },
    "mmifnd": {
        "name": "MMIFND",
        "size": "28,085 items, 7 Indian languages",
        "status": "supported if you obtain the CSV from the authors",
        "why": "the only large Indic multimodal set",
    },
    "indic-ooc": {
        "name": "Indic-OOC (ours)",
        "size": "as many as you collect",
        "status": "built by us from real forwarded screenshots",
        "why": "the only set that tests screenshot input in Indian languages",
    },
}


def show_registry() -> None:
    print(f"\n{'key':<14}{'name':<18}{'size':<30}status")
    print("-" * 96)
    for k, v in REGISTRY.items():
        print(f"{k:<14}{v['name']:<18}{v['size']:<30}{v['status']}")
    print("\nWhy each one: ")
    for k, v in REGISTRY.items():
        print(f"  {v['name']:<18} {v['why']}")
    print()


def fetch_verite() -> Path:
    """VERITE ships as a small CSV of captions, image URLs and labels."""
    import httpx
    import io, zipfile
    RAW.mkdir(parents=True, exist_ok=True)
    target = RAW / "VERITE.csv"
    if target.exists() and target.stat().st_size > 1000:
        print(f"already have {target}")
        return target

    # Zenodo zip first - this is the authors' current distribution
    try:
        print(f"trying Zenodo: {VERITE_ZIP_URL}")
        r = httpx.get(VERITE_ZIP_URL, timeout=120, follow_redirects=True)
        if r.status_code == 200 and len(r.content) > 5000:
            zf = zipfile.ZipFile(io.BytesIO(r.content))
            names = [n for n in zf.namelist()
                     if n.lower().endswith(".csv") and "__MACOSX" not in n]
            # prefer the main file over the articles index
            names.sort(key=lambda n: ("articles" in n.lower(), len(n)))
            if names:
                target.write_bytes(zf.read(names[0]))
                print(f"  extracted {names[0]} -> {target} "
                      f"({target.stat().st_size // 1024} KB)")
                return target
            print(f"  zip had no CSV: {zf.namelist()[:6]}")
    except Exception as exc:                 # noqa: BLE001
        print(f"  Zenodo failed: {type(exc).__name__}")

    for url in VERITE_CSV_URLS:
        try:
            print(f"trying {url}")
            r = httpx.get(url, timeout=60, follow_redirects=True)
            if r.status_code == 200 and len(r.content) > 1000:
                target.write_bytes(r.content)
                print(f"saved {target}  ({len(r.content)//1024} KB)")
                return target
        except Exception as exc:             # noqa: BLE001
            print(f"  failed: {type(exc).__name__}")

    raise SystemExit(
        "\nCould not download VERITE automatically.\n\n"
        "Do it by hand - it is a 110 KB file:\n"
        "  1. open  https://zenodo.org/records/10474450\n"
        "  2. download VERITE.zip and unzip it\n"
        f"  3. put the CSV at  {target}\n"
        "  4. run this command again\n\n"
        "VERITE is optional. Fakeddit is the dataset that matters:\n"
        "  python3 -m train.fakeddit --rows 20000 --images\n")


def normalise_verite(csv_path: Path) -> List[Dict]:
    """VERITE labels are true / miscaptioned / out-of-context. We map them onto
    our three answers. 'miscaptioned' and 'out-of-context' both mean the photo
    does not belong to the story, which is our OUT_OF_CONTEXT."""
    mapping = {
        "true": "IN_CONTEXT",
        "miscaptioned": "OUT_OF_CONTEXT",
        "out-of-context": "OUT_OF_CONTEXT",
        "ooc": "OUT_OF_CONTEXT",
    }
    rows: List[Dict] = []
    with csv_path.open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        cols = {c.lower().strip(): c for c in (reader.fieldnames or [])}

        def pick(*names):
            for n in names:
                if n in cols:
                    return cols[n]
            return None

        c_cap = pick("caption", "text", "claim")
        c_lab = pick("label", "class", "ground_truth")
        c_img = pick("image_path", "image", "img_path", "image_url", "url")

        if not (c_cap and c_lab):
            raise SystemExit(
                f"Unexpected VERITE columns: {reader.fieldnames}\n"
                "Open the CSV and tell normalise_verite which columns to use.")

        for i, r in enumerate(reader):
            raw = (r.get(c_lab) or "").strip().lower().replace("_", "-")
            label = mapping.get(raw)
            if not label:
                continue
            rows.append({
                "id": f"verite-{i}",
                "caption": (r.get(c_cap) or "").strip(),
                "image": (r.get(c_img) or "").strip() if c_img else "",
                "label": label,
                "dataset": "verite",
            })
    return rows


def normalise_generic(csv_path: Path, dataset: str) -> List[Dict]:
    """For COSMOS / MMIFND once you have their CSV. Expects caption, label and
    an image column; adjust the names here if theirs differ."""
    rows: List[Dict] = []
    with csv_path.open(newline="", encoding="utf-8", errors="replace") as f:
        for i, r in enumerate(csv.DictReader(f)):
            low = {k.lower().strip(): (v or "").strip() for k, v in r.items()}
            lab = low.get("label", "").lower()
            if lab in ("1", "true", "pristine", "real"):
                label = "IN_CONTEXT"
            elif lab in ("0", "false", "falsified", "ooc", "out-of-context"):
                label = "OUT_OF_CONTEXT"
            else:
                continue
            rows.append({
                "id": f"{dataset}-{i}",
                "caption": low.get("caption") or low.get("text", ""),
                "image": low.get("image") or low.get("image_path", ""),
                "label": label,
                "dataset": dataset,
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="verite",
                    choices=list(REGISTRY.keys()))
    ap.add_argument("--csv", type=Path,
                    help="path to the CSV, for datasets you downloaded yourself")
    ap.add_argument("--out", type=Path, default=DATA / "verite.jsonl")
    ap.add_argument("--list", action="store_true", help="show the dataset table")
    args = ap.parse_args()

    if args.list:
        show_registry()
        return

    info = REGISTRY[args.dataset]
    if "NOT usable" in info["status"]:
        print(f"\n{info['name']}: {info['status']}")
        print("Cite it in the survey, do not try to train on it this week.\n")
        sys.exit(1)

    if args.dataset == "verite":
        rows = normalise_verite(args.csv or fetch_verite())
    else:
        if not args.csv or not args.csv.exists():
            raise SystemExit(f"{info['name']} needs --csv <path to their CSV>")
        rows = normalise_generic(args.csv, args.dataset)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    print(f"\n{len(rows)} rows -> {args.out}")
    for k, v in sorted(counts.items()):
        print(f"   {k:24s} {v}")
    print("\nNext:  python -m train.finetune_muril --data", args.out)


if __name__ == "__main__":
    main()
