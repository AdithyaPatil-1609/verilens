"""Load the Fakeddit training set into the graph as a labelled reference corpus.

    python3 -m scripts.load_dataset            # load everything on disk
    python3 -m scripts.load_dataset --stats    # just count what is already there
    python3 -m scripts.load_dataset --clear    # remove it again

Why put training data in the provenance graph at all? Two reasons, and only the
second one is interesting.

The dull reason: it makes the scale of the dataset visible. 12,974 photographs
with human labels is the honest answer to "which dataset did you train on", and
a number on a slide is weaker than nodes you can query.

The real reason: it makes the system know things it did not know before. Every
sample is stored under the perceptual hash of its actual image, in the same
band index that real checks use. So when somebody checks a photograph that
happens to be in Fakeddit, we already hold a human-assigned label for it, and
we can say so.

These nodes are deliberately kept separate from checks real users made. They
carry :Sample, not :Photo, and every node has origin='fakeddit' so the whole
corpus can be counted or removed in one query. Mixing a training set into the
record of what people actually checked would make both meaningless.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config                        # noqa: E402
from app.graph import _connect, bands, phash  # noqa: E402

DATA = ROOT / "train" / "data" / "fakeddit.jsonl"

WRITE = """
UNWIND $rows AS row
MERGE (s:Sample {phash: row.phash})
  ON CREATE SET s.origin     = 'fakeddit',
                s.label      = row.label,
                s.subtype    = row.subtype,
                s.sample_id  = row.id,
                s.bands      = row.bands
MERGE (c:Claim {text: row.caption})
  ON CREATE SET c.origin = 'fakeddit', c.language = 'en'
MERGE (s)-[:CLAIMED_AS]->(c)
MERGE (l:Label {name: row.label})
MERGE (s)-[:LABELLED]->(l)
"""

STATS = """
MATCH (s:Sample {origin:'fakeddit'})
OPTIONAL MATCH (s)-[:LABELLED]->(l:Label)
WITH l.name AS label, count(s) AS n
RETURN label, n ORDER BY n DESC
"""

TOTALS = """
MATCH (s:Sample {origin:'fakeddit'})
OPTIONAL MATCH (s)-[:CLAIMED_AS]->(c:Claim)
RETURN count(DISTINCT s) AS samples, count(DISTINCT c) AS claims
"""

CLEAR = """
MATCH (n) WHERE n.origin = 'fakeddit'
CALL { WITH n DETACH DELETE n } IN TRANSACTIONS OF 2000 ROWS
"""

INDEXES = [
    "CREATE INDEX sample_phash IF NOT EXISTS FOR (s:Sample) ON (s.phash)",
    "CREATE INDEX sample_bands IF NOT EXISTS FOR (s:Sample) ON (s.bands)",
    "CREATE INDEX label_name   IF NOT EXISTS FOR (l:Label)  ON (l.name)",
]


def rows_from_disk(limit: int = 0):
    """Yield one dict per sample whose image actually downloaded.

    Hashing is the slow part - a few thousand JPEGs - so it happens here, once,
    rather than inside the write transaction where it would hold a database
    connection open for no reason.
    """
    if not DATA.exists():
        raise SystemExit(
            f"No dataset at {DATA}\n"
            "Run:  python3 -m train.fakeddit --rows 20000 --images")

    seen, skipped = set(), 0
    for i, line in enumerate(DATA.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        p = r.get("image_path")
        if not p or not Path(p).exists():
            skipped += 1
            continue
        try:
            h = phash(Path(p).read_bytes())
        except Exception:                     # noqa: BLE001 - a corrupt jpeg
            skipped += 1
            continue
        if h in seen:                         # the same picture twice
            skipped += 1
            continue
        seen.add(h)
        yield {
            "phash": h,
            "bands": bands(h),
            "label": r.get("label") or "UNKNOWN",
            "subtype": r.get("fakeddit_subtype") or "",
            "id": r.get("id") or "",
            "caption": (r.get("caption") or "")[:400] or "(no caption)",
        }
        if limit and len(seen) >= limit:
            break
    print(f"  hashed {len(seen)} images, skipped {skipped}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="stop after N samples")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--clear", action="store_true")
    args = ap.parse_args()

    drv = _connect()
    if drv is None:
        raise SystemExit(
            "Could not connect to Neo4j.\n"
            "Check NEO4J_URI and NEO4J_PASSWORD in .env, and that the AuraDB "
            "instance is running (it pauses after a few days idle).")

    if args.clear:
        with drv.session() as s:
            s.run(CLEAR)
        print("removed every node with origin='fakeddit'")
        return

    if args.stats:
        with drv.session() as s:
            t = s.run(TOTALS).single()
            print(f"\n  samples  {t['samples']:,}")
            print(f"  claims   {t['claims']:,}\n")
            for rec in s.run(STATS):
                if rec["label"]:
                    print(f"    {rec['label']:22s} {rec['n']:,}")
        return

    print(f"reading {DATA.name} ...")
    t0 = time.time()
    rows = list(rows_from_disk(args.limit))
    if not rows:
        raise SystemExit("Nothing to load.")
    counts = Counter(r["label"] for r in rows)
    print(f"  {len(rows):,} samples: " + "  ".join(f"{k} {v:,}" for k, v in counts.items()))

    with drv.session() as s:
        for stmt in INDEXES:
            s.run(stmt)
        print("\nwriting to Neo4j ...")
        done = 0
        for i in range(0, len(rows), args.batch):
            chunk = rows[i:i + args.batch]
            s.run(WRITE, rows=chunk)
            done += len(chunk)
            pct = 100 * done / len(rows)
            print(f"  {done:,}/{len(rows):,}  ({pct:.0f}%)", end="\r", flush=True)
        print(" " * 40, end="\r")

        t = s.run(TOTALS).single()
        print(f"\ndone in {time.time()-t0:.0f}s")
        print(f"  Sample nodes  {t['samples']:,}")
        print(f"  Claim nodes   {t['claims']:,}")

    print("\nThese are tagged origin='fakeddit' and labelled :Sample, so they stay")
    print("separate from photos real users checked. Remove them any time with")
    print("    python3 -m scripts.load_dataset --clear")


if __name__ == "__main__":
    main()
