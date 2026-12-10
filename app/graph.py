"""Neo4j AuraDB - the provenance graph.

This is not a cache and not a log table. It is the part of the project that a
normal SQL database could not show as well, and it is worth a minute of your
demo on its own.

    (:Photo {phash})-[:APPEARS_ON {first_seen}]->(:Page {url, published})
    (:Page)-[:PUBLISHED_BY]->(:Source {domain, credibility})
    (:Photo)-[:CLAIMED_AS]->(:Claim {text, language, verdict})
    (:Check)-[:OF_PHOTO]->(:Photo)

The question this answers, which a row-based store answers badly:

    "Has this same photograph been used for more than one different claim?"

A photo with one claim is ordinary. A photo attached to six unrelated claims in
four languages is a recycled image, and the graph shows that at a glance.
"""

import hashlib
from datetime import datetime, timezone
from typing import List, Optional

from . import config
from .schemas import Evidence, ImageRead

_driver = None
_failed: Optional[str] = None

SCHEMA = [
    "CREATE CONSTRAINT photo_phash IF NOT EXISTS "
    "FOR (p:Photo) REQUIRE p.phash IS UNIQUE",
    "CREATE CONSTRAINT page_url IF NOT EXISTS "
    "FOR (p:Page) REQUIRE p.url IS UNIQUE",
    "CREATE CONSTRAINT source_domain IF NOT EXISTS "
    "FOR (s:Source) REQUIRE s.domain IS UNIQUE",
    "CREATE CONSTRAINT check_id IF NOT EXISTS "
    "FOR (c:Check) REQUIRE c.id IS UNIQUE",
    # band index: makes the near-duplicate lookup a seek instead of a scan
    "CREATE INDEX photo_bands IF NOT EXISTS FOR (p:Photo) ON (p.bands)",
]


def phash(image_bytes: bytes) -> str:
    """DCT-based perceptual hash.

    A forwarded photo gets resized and re-compressed every time it is passed
    on, so an exact byte hash is useless - the same picture would look like a
    new one at every hop. This takes a 32x32 grey version, runs a discrete
    cosine transform, and keeps only the 8x8 low-frequency corner. Those
    coefficients describe the broad structure of the image and barely move
    under scaling or JPEG compression.

    We tried plain average-hash first; it flipped a bit on a simple
    resize-and-recompress, which would have broken the cache and split one
    photo into several nodes in the graph. The test for that is in
    smoke_test.py and it should stay there.
    """
    try:
        import io
        import numpy as np
        from PIL import Image

        im = Image.open(io.BytesIO(image_bytes)).convert("L").resize(
            (32, 32), Image.Resampling.LANCZOS)
        a = np.asarray(im, dtype=np.float64)

        # 2-D DCT-II, separable: rows then columns
        n = 32
        k = np.arange(n)
        basis = np.cos(np.pi * (2 * k[:, None] + 1) * k[None, :] / (2 * n))
        dct = basis.T @ a @ basis

        low = dct[:8, :8].flatten()
        # drop the DC term: it only carries overall brightness
        med = np.median(low[1:])
        bits = "".join("1" if v > med else "0" for v in low)
        return f"p{int(bits, 2):016x}"
    except Exception:                        # noqa: BLE001
        return "s" + hashlib.sha256(image_bytes).hexdigest()[:16]


def hamming(a: str, b: str) -> int:
    """Distance between two hashes. Under about 8 bits means 'the same photo'."""
    if len(a) != len(b) or a[0] != b[0]:
        return 64
    return bin(int(a[1:], 16) ^ int(b[1:], 16)).count("1")


NEAR_DUPLICATE_BITS = 8


def bands(h: str, n: int = 4) -> list:
    """Split the hash into n chunks and return them as keys.

    Two versions of the same photo differ by a bit or two after resizing, so
    their full hashes are NOT equal - which would create a separate node for
    every forward and ruin the 'this photo was reused' query. Splitting into
    bands fixes that: a couple of flipped bits can only damage the band they
    land in, so the other bands still match exactly and we can find the
    original node. This is locality-sensitive hashing, done the cheap way.
    """
    if not h or h[0] == "s":                 # sha fallback: no banding possible
        return [h]
    body = h[1:]
    size = max(1, len(body) // n)
    return [f"{i}:{body[i * size:(i + 1) * size]}" for i in range(n)]


def _connect():
    global _driver, _failed
    if _driver is not None or _failed:
        return _driver
    if not config.ENABLE_GRAPH:
        _failed = "graph: disabled or NEO4J_URI not set"
        return None
    try:
        from neo4j import GraphDatabase
        _driver = GraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
        )
        _driver.verify_connectivity()
        with _driver.session() as s:
            for stmt in SCHEMA:
                s.run(stmt)
        return _driver
    except Exception as exc:                 # noqa: BLE001
        _failed = f"graph: unavailable ({type(exc).__name__})"
        _driver = None
        return None


def status_note() -> Optional[str]:
    _connect()
    return _failed


FIND_NEAR = """
MATCH (p:Photo)
WHERE any(b IN p.bands WHERE b IN $bands)
RETURN p.phash AS phash
"""

WRITE = """
MERGE (ph:Photo {phash: $phash})
  ON CREATE SET ph.first_seen = $now, ph.times_checked = 1, ph.bands = $bands
  ON MATCH  SET ph.times_checked = coalesce(ph.times_checked, 0) + 1

CREATE (ck:Check {id: $check_id, at: $now, verdict: $verdict,
                  confidence: $confidence, language: $language})
MERGE (ck)-[:OF_PHOTO]->(ph)

MERGE (cl:Claim {key: $claim_key})
  ON CREATE SET cl.text = $claim_text, cl.language = $language,
                cl.first_seen = $now
MERGE (ph)-[r:CLAIMED_AS]->(cl)
  ON CREATE SET r.first_seen = $now, r.count = 1
  ON MATCH  SET r.count = coalesce(r.count, 0) + 1

WITH ph
UNWIND $pages AS page
  MERGE (pg:Page {url: page.url})
    ON CREATE SET pg.title = page.title, pg.published = page.published
  MERGE (src:Source {domain: page.domain})
    ON CREATE SET src.credibility = page.credibility
  MERGE (pg)-[:PUBLISHED_BY]->(src)
  MERGE (ph)-[a:APPEARS_ON]->(pg)
    ON CREATE SET a.first_seen = $now, a.similarity = page.similarity
"""

COUNT_CLAIMS = """
MATCH (ph:Photo {phash: $phash})-[:CLAIMED_AS]->(cl:Claim)
RETURN count(DISTINCT coalesce(cl.key, cl.text)) AS n
"""

REUSE_REPORT = """
MATCH (ph:Photo)-[:CLAIMED_AS]->(cl:Claim)
WITH ph, collect(DISTINCT coalesce(cl.text, cl.key)) AS claims,
     count(DISTINCT coalesce(cl.key, cl.text)) AS n
WHERE n > 1
RETURN ph.phash AS phash, n AS distinct_claims, claims
ORDER BY n DESC LIMIT 25
"""


GRAPH_VIEW = """
MATCH (ph:Photo {phash: $phash})
OPTIONAL MATCH (ph)-[:CLAIMED_AS]->(cl:Claim)
WITH ph, collect(DISTINCT {text: cl.text, language: cl.language,
                           first_seen: cl.first_seen}) AS claims
OPTIONAL MATCH (ph)-[:APPEARS_ON]->(pg:Page)-[:PUBLISHED_BY]->(src:Source)
WITH ph, claims, collect(DISTINCT {url: pg.url, title: pg.title,
                                   published: pg.published,
                                   domain: src.domain,
                                   credibility: src.credibility}) AS pages
RETURN ph.phash           AS phash,
       ph.first_seen      AS first_seen,
       ph.times_checked   AS times_checked,
       [c IN claims WHERE c.text IS NOT NULL][..8]  AS claims,
       [p IN pages WHERE p.url IS NOT NULL][..8]    AS pages
"""


DATASET_STATS = """
MATCH (s:Sample {origin:'fakeddit'})
OPTIONAL MATCH (s)-[:LABELLED]->(l:Label)
WITH l.name AS label, count(s) AS n
RETURN label, n ORDER BY n DESC
"""

DATASET_TOTALS = """
MATCH (s:Sample {origin:'fakeddit'})
OPTIONAL MATCH (s)-[:CLAIMED_AS]->(c:Claim)
RETURN count(DISTINCT s) AS samples, count(DISTINCT c) AS claims
"""

KNOWN_SAMPLE = """
MATCH (s:Sample)
WHERE s.origin = 'fakeddit' AND any(b IN s.bands WHERE b IN $bands)
RETURN s.phash AS phash, s.label AS label, s.subtype AS subtype
LIMIT 25
"""


def dataset_stats() -> dict:
    """How much of the training corpus is in the graph, and how it is labelled."""
    drv = _connect()
    if drv is None:
        return {}
    try:
        with drv.session() as s:
            t = s.run(DATASET_TOTALS).single()
            by = [{"label": r["label"], "n": r["n"]}
                  for r in s.run(DATASET_STATS) if r["label"]]
            return {"samples": t["samples"] if t else 0,
                    "claims": t["claims"] if t else 0,
                    "by_label": by}
    except Exception:                        # noqa: BLE001
        return {}


def known_label(image_hash: str) -> Optional[dict]:
    """Does the labelled corpus already contain this exact photograph?

    The whole dataset is stored under the perceptual hash of its real image, in
    the same band index live checks use. So this is a free lookup: if a user
    happens to check a picture that is in Fakeddit, a human already labelled it
    and we can say so rather than pretending we worked it out ourselves.
    """
    drv = _connect()
    if drv is None or not image_hash:
        return None
    try:
        with drv.session() as s:
            for rec in s.run(KNOWN_SAMPLE, bands=bands(image_hash)):
                if hamming(rec["phash"], image_hash) <= NEAR_DUPLICATE_BITS:
                    return {"label": rec["label"], "subtype": rec["subtype"],
                            "dataset": "Fakeddit"}
    except Exception:                        # noqa: BLE001
        return None
    return None


def graph_view(image_hash: str) -> dict:
    """Everything the graph knows about one photograph, for drawing.

    This is what the database is FOR, and until now none of it was visible.
    One photo node, the claims people have attached to it, and the pages it has
    actually appeared on. When the same photograph hangs off three unrelated
    claims, that fan-out is the finding - and it is far more convincing drawn
    than described.
    """
    drv = _connect()
    if drv is None:
        return {}
    try:
        with drv.session() as s:
            # The hash we were given may differ by a bit or two from the node we
            # stored, so resolve through the band index first, exactly as a
            # write does. Otherwise a re-forwarded copy draws an empty graph.
            target = image_hash
            for rec in s.run(FIND_NEAR, bands=bands(image_hash)):
                if hamming(rec["phash"], image_hash) <= NEAR_DUPLICATE_BITS:
                    target = rec["phash"]
                    break
            rec = s.run(GRAPH_VIEW, phash=target).single()
            return dict(rec) if rec else {}
    except Exception:                        # noqa: BLE001
        return {}


def claim_identity(read: ImageRead) -> str:
    """What makes two claims the SAME claim.

    The words printed in the picture, lowercased, with punctuation and runs of
    whitespace removed. Two forwards of the same card produce the same key; a
    second model run over the same card produces the same key; a genuinely
    different caption on the same photograph does not.

    Falls back to the model's summary only when the picture carries no text at
    all, which is the one case where there is nothing better to key on.
    """
    import re
    import unicodedata

    text = (read.caption_text or "").strip()
    if len(text) < 12:
        text = (read.claimed_event or "(no caption)").strip()
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:200] or "(no caption)"


def record(check_id: str, image_hash: str, read: ImageRead,
           evidence: List[Evidence], verdict: str, confidence: float) -> int:
    """Write one verification into the graph. Returns how many DIFFERENT claims
    this photograph has now been attached to - that number is the demo moment."""
    drv = _connect()
    if drv is None:
        return 0
    now = datetime.now(timezone.utc).isoformat()
    pages = [{
        "url": e.url, "title": e.title[:300], "domain": e.domain,
        "published": e.published, "credibility": float(e.credibility),
        "similarity": float(e.similarity),
    } for e in evidence if e.url]

    claim = (read.claimed_event or read.caption_text or "(no caption)")[:500]
    claim_key = claim_identity(read)
    band_keys = bands(image_hash)
    try:
        with drv.session() as s:
            # A re-forwarded copy of the same photo hashes a bit or two
            # differently. Reuse the existing node if we already have one that
            # is close enough, so the reuse count stays correct.
            for rec in s.run(FIND_NEAR, bands=band_keys):
                if hamming(rec["phash"], image_hash) <= NEAR_DUPLICATE_BITS:
                    image_hash = rec["phash"]
                    break

            s.run(WRITE, phash=image_hash, now=now, check_id=check_id, bands=band_keys,
                  verdict=verdict, confidence=float(confidence),
                  language=read.language_code, claim_text=claim,
                  claim_key=claim_key, pages=pages)
            rec = s.run(COUNT_CLAIMS, phash=image_hash).single()
            return int(rec["n"]) if rec else 0
    except Exception:                        # noqa: BLE001
        return 0


def reuse_report() -> List[dict]:
    """Photos attached to more than one distinct claim. Show this in the demo."""
    drv = _connect()
    if drv is None:
        return []
    try:
        with drv.session() as s:
            return [dict(r) for r in s.run(REUSE_REPORT)]
    except Exception:                        # noqa: BLE001
        return []
