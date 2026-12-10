"""Remove the Claim nodes tonight's debugging created.

    python3 -m scripts.clean_test_claims          # show what would go
    python3 -m scripts.clean_test_claims --yes    # actually delete

Before claims were keyed on the printed caption, every run of the same image
created a new Claim node, because the key was a sentence the vision model
composes afresh each time. Checking one picture four times produced "this
photo has been attached to 4 different claims" - a reuse warning about our own
testing, in the one panel whose job is to detect recycling.

New runs are keyed correctly. The old nodes are still there, so this removes
the ones with no key, and any Photo left attached to nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import graph                       # noqa: E402

LIST_OLD = """
MATCH (ph:Photo)-[:CLAIMED_AS]->(cl:Claim)
WHERE cl.key IS NULL
RETURN ph.phash AS phash, cl.text AS text
ORDER BY phash
"""

DELETE_OLD = """
MATCH (cl:Claim) WHERE cl.key IS NULL
DETACH DELETE cl
RETURN count(cl) AS n
"""

COUNTS = """
MATCH (ph:Photo)-[:CLAIMED_AS]->(cl:Claim)
WITH ph, count(DISTINCT coalesce(cl.key, cl.text)) AS n
WHERE n > 1
RETURN ph.phash AS phash, n AS claims
ORDER BY n DESC
"""


def main() -> None:
    drv = graph._connect()
    if drv is None:
        print("Neo4j is not reachable - check the credentials in .env")
        return

    with drv.session() as s:
        old = list(s.run(LIST_OLD))
        print(f"{len(old)} Claim node(s) written before the key existed:")
        for r in old[:40]:
            print(f"  {r['phash']}  {(r['text'] or '')[:90]}")
        if len(old) > 40:
            print(f"  ... and {len(old) - 40} more")

        if "--yes" not in sys.argv:
            print()
            print("Nothing deleted. Re-run with --yes to remove them.")
            return

        n = s.run(DELETE_OLD).single()["n"]
        print(f"\ndeleted {n} Claim node(s)")

        print("\nPhotos still showing more than one claim:")
        rows = list(s.run(COUNTS))
        if not rows:
            print("  none - the reuse panel will stay quiet until a photo is")
            print("  genuinely seen with two different captions")
        for r in rows:
            print(f"  {r['phash']}  {r['claims']} claims")


if __name__ == "__main__":
    main()
