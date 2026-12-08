"""Seeds the Neo4j graph with a few realistic records so the provenance query
has something to show on a fresh database.

Use it only to rehearse and to check your Cypher. Everything it writes is
tagged `seeded: true`, and --clear removes exactly those nodes, so your real
checks are never mixed up with demo data.

    python scripts/seed_graph.py            # add demo records
    python scripts/seed_graph.py --show     # run the reuse query
    python scripts/seed_graph.py --clear    # remove seeded data only
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config                                   # noqa: E402

# One photograph, four different claims, four languages. This is the pattern
# the graph is meant to expose: a recycled image.
SEED = [
    {"phash": "pdemo000000000a1", "claim": "Floods in our city yesterday",
     "lang": "mr-IN", "verdict": "OUT_OF_CONTEXT",
     "pages": [("https://reuters.com/world/thailand-floods-2016", "Floods hit southern Thailand",
                "reuters.com", "2016-01-12", 1.0)]},
    {"phash": "pdemo000000000a1", "claim": "Chennai under water today",
     "lang": "ta-IN", "verdict": "OUT_OF_CONTEXT",
     "pages": [("https://reuters.com/world/thailand-floods-2016", "Floods hit southern Thailand",
                "reuters.com", "2016-01-12", 1.0)]},
    {"phash": "pdemo000000000a1", "claim": "Aaj ki barish ka hal dekhiye",
     "lang": "hi-IN", "verdict": "OUT_OF_CONTEXT",
     "pages": [("https://reuters.com/world/thailand-floods-2016", "Floods hit southern Thailand",
                "reuters.com", "2016-01-12", 1.0)]},
    {"phash": "pdemo000000000a1", "claim": "Breaking: our district flooded",
     "lang": "en-IN", "verdict": "OUT_OF_CONTEXT",
     "pages": [("https://reuters.com/world/thailand-floods-2016", "Floods hit southern Thailand",
                "reuters.com", "2016-01-12", 1.0)]},
    # a second photo, used honestly, for contrast
    {"phash": "pdemo000000000b2", "claim": "Metro line opened in Bengaluru today",
     "lang": "en-IN", "verdict": "IN_CONTEXT",
     "pages": [("https://thehindu.com/news/metro-line-opens", "New metro line opens in Bengaluru",
                "thehindu.com", "2026-11-28", 0.9)]},
]

WRITE = """
MERGE (ph:Photo {phash: $phash})
  ON CREATE SET ph.first_seen = $now, ph.times_checked = 1, ph.seeded = true
  ON MATCH  SET ph.times_checked = coalesce(ph.times_checked,0)+1
MERGE (cl:Claim {text: $claim})
  ON CREATE SET cl.language = $lang, cl.first_seen = $now, cl.seeded = true
MERGE (ph)-[r:CLAIMED_AS]->(cl) ON CREATE SET r.first_seen = $now
WITH ph
UNWIND $pages AS pg
  MERGE (p:Page {url: pg.url})
    ON CREATE SET p.title = pg.title, p.published = pg.published, p.seeded = true
  MERGE (s:Source {domain: pg.domain})
    ON CREATE SET s.credibility = pg.credibility, s.seeded = true
  MERGE (p)-[:PUBLISHED_BY]->(s)
  MERGE (ph)-[:APPEARS_ON]->(p)
"""

REUSE = """
MATCH (ph:Photo)-[:CLAIMED_AS]->(cl:Claim)
WITH ph, collect(DISTINCT cl.text) AS claims,
     collect(DISTINCT cl.language) AS langs, count(DISTINCT cl) AS n
WHERE n > 1
OPTIONAL MATCH (ph)-[:APPEARS_ON]->(pg:Page)
WITH ph, claims, langs, n, min(pg.published) AS earliest
RETURN ph.phash AS photo, n AS distinct_claims, langs AS languages,
       earliest AS earliest_known, claims
ORDER BY n DESC
"""

CLEAR = """
MATCH (n) WHERE n.seeded = true DETACH DELETE n
"""


def driver():
    if not config.ENABLE_GRAPH:
        raise SystemExit("Graph disabled. Set NEO4J_URI and ENABLE_GRAPH=true in .env")
    from neo4j import GraphDatabase
    d = GraphDatabase.driver(config.NEO4J_URI,
                             auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
    d.verify_connectivity()
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clear", action="store_true")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    d = driver()
    now = datetime.now(timezone.utc).isoformat()

    with d.session() as s:
        if args.clear:
            s.run(CLEAR)
            print("seeded demo data removed")
            return

        if not args.show:
            for rec in SEED:
                pages = [{"url": u, "title": t, "domain": dom,
                          "published": pub, "credibility": c}
                         for u, t, dom, pub, c in rec["pages"]]
                s.run(WRITE, phash=rec["phash"], claim=rec["claim"],
                      lang=rec["lang"], now=now, pages=pages)
            print(f"seeded {len(SEED)} records")

        print("\nPhotos used for more than one claim:\n")
        rows = list(s.run(REUSE))
        if not rows:
            print("  (none yet)")
        for r in rows:
            print(f"  photo {r['photo']}")
            print(f"    {r['distinct_claims']} different claims "
                  f"in {len(r['languages'])} languages: {', '.join(r['languages'])}")
            print(f"    earliest known publication: {r['earliest_known']}")
            for c in r["claims"]:
                print(f"      - {c}")
            print()

    d.close()
    print("Cypher used (show this to your guide):\n")
    print(REUSE.strip())


if __name__ == "__main__":
    main()
