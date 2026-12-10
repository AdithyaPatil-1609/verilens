"""Time every Neo4j query the request path makes.

    python3 -m scripts.time_graph

Loading 12,854 training samples into the same database made every check time
out. This says which query is responsible rather than guessing. Anything over
about a second here is a problem: the whole pipeline has a 35-second budget and
most of it belongs to the image search, not the database.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import graph                                   # noqa: E402
from app.graph import phash                             # noqa: E402

SAMPLE = ROOT / "demo" / "dataset_samples" / "1_be582r.jpg"


def timed(label, fn):
    t = time.perf_counter()
    try:
        out = fn()
        ms = (time.perf_counter() - t) * 1000
        flag = "SLOW" if ms > 1000 else "ok  "
        print(f"  {flag} {label:18s} {ms:8.0f} ms   {out}")
    except Exception as exc:                             # noqa: BLE001
        ms = (time.perf_counter() - t) * 1000
        print(f"  FAIL {label:18s} {ms:8.0f} ms   {type(exc).__name__}: {exc}")


def main() -> None:
    if not SAMPLE.exists():
        raise SystemExit(f"No sample image at {SAMPLE}")
    h = phash(SAMPLE.read_bytes())
    print(f"\nphash of the test image: {h}\n")

    timed("known_label", lambda: graph.known_label(h))
    timed("graph_view", lambda: "found" if graph.graph_view(h) else "empty")
    timed("dataset_stats", lambda: graph.dataset_stats().get("samples"))
    timed("reuse_report", lambda: f"{len(graph.reuse_report())} rows")

    print("\nCounting what is in the database ...")
    drv = graph._connect()
    if drv is None:
        raise SystemExit("could not connect")
    with drv.session() as s:
        for label in ("Photo", "Sample", "Claim", "Page", "Source", "Check"):
            t = time.perf_counter()
            n = s.run(f"MATCH (n:{label}) RETURN count(n) AS n").single()["n"]
            print(f"  {label:8s} {n:8,}   ({(time.perf_counter()-t)*1000:.0f} ms)")

        print("\nIndexes present:")
        for rec in s.run("SHOW INDEXES YIELD name, labelsOrTypes, properties, state"):
            print(f"  {rec['name']:22s} {rec['labelsOrTypes']} {rec['properties']} "
                  f"{rec['state']}")


if __name__ == "__main__":
    main()
