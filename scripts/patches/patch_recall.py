"""Undo the damage the token budget did, and search the claim properly.

Run from the repo root:  python3 scripts/patch_recall.py
Idempotent.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def edit(rel, old, new, label):
    p = ROOT / rel
    s = p.read_text()
    if new in s:
        print(f"  skip  {label} (already applied)")
        return
    if s.count(old) != 1:
        print(f"  FAIL  {label}: found {s.count(old)} matches, expected 1")
        sys.exit(1)
    p.write_text(s.replace(old, new))
    print(f"  ok    {label}")


# --------------------------------------------------------------- 1. ordering
# photo_box and photo_kind were the LAST two keys in the schema. Capping the
# answer at 600 tokens cut the JSON off before it reached them, so the crop
# never happened and the portrait guard never fired - which is why the same
# image went from 5 checked pages to 2.
#
# Raising the cap fixes today's failure. Putting the keys we cannot work
# without FIRST fixes the whole class of it: if a future answer is truncated,
# we lose the long prose description, not the geometry.
p = ROOT / "app/vision.py"
src = p.read_text()
m = re.search(r'\{\n(  "caption_text".*?)\n\}', src, re.S)
if m is None:
    print("  FAIL  could not find the READ_PROMPT schema block")
    sys.exit(1)

body = m.group(1)
fields = {}
order_found = []
for line in body.split("\n"):
    k = re.match(r'  "(\w+)":', line)
    if k:
        fields[k.group(1)] = line
        order_found.append(k.group(1))

WANT = ["photo_box", "photo_kind", "language_code", "language_name",
        "claimed_event", "claimed_place", "claimed_time", "scene",
        "notes", "caption_text"]
if sorted(WANT) != sorted(order_found):
    print(f"  FAIL  schema keys changed: {order_found}")
    sys.exit(1)

if order_found == WANT:
    print("  skip  vision: schema order (already applied)")
else:
    lines = [fields[k] for k in WANT]
    # the last line must not carry a trailing comma
    lines[-1] = lines[-1].rstrip().rstrip(",")
    for i in range(len(lines) - 1):
        if not lines[i].rstrip().endswith(","):
            lines[i] = lines[i].rstrip() + ","
    src = src.replace(m.group(0), "{\n" + "\n".join(lines) + "\n}")
    p.write_text(src)
    print("  ok    vision: geometry keys first, transcription last")

edit("app/vision.py", "    }], max_tokens=600)", "    }], max_tokens=900)",
     "vision: token cap back to 900")

# The 30-word bound made claimed_event a worse search query - the claim search
# dropped from 4 trusted outlets to 1 on the same image. Generation is no
# longer the bottleneck, so take the bound off the one field a later search
# depends on.
edit("app/vision.py",
     '  "claimed_event": "what the caption claims is happening, in English, one sentence of at most 30 words",',
     '  "claimed_event": "what the caption claims is happening, in English, one sentence",',
     "vision: claimed_event unbounded again")

# ----------------------------------------------------- 2. say when it is lost
edit("app/pipeline.py",
     '''    if read.photo_kind:
        degraded.append(f"photo kind: {read.photo_kind}")''',
     '''    if read.photo_kind:
        degraded.append(f"photo kind: {read.photo_kind}")
    else:
        # Silence here used to be invisible. When the model's answer was cut
        # short we simply stopped cropping and stopped sparing portraits, and
        # the only symptom was worse evidence three steps later.
        degraded.append("read: no photo_kind returned - answer may be truncated")
    if not read.photo_box:
        degraded.append("read: no photo_box returned - searching the full frame")''',
     "pipeline: report a truncated read instead of hiding it")

# ------------------------------------------------- 3. search the claim better
edit("app/evidence.py",
     '''async def search_claim(claim: str, place: str = "") -> Tuple[List[Evidence], str]:''',
     '''async def search_claim(claim: str, place: str = "",
                       native: str = "") -> Tuple[List[Evidence], str]:''',
     "evidence: search_claim takes the native headline")

edit("app/evidence.py",
     '''    q = " ".join(x for x in (claim, place) if x).strip()
    if len(q) < 12:                      # nothing substantive to search for
        return [], ""

    try:
        items = await _serpapi_web(q[:300])
    except Exception as exc:             # noqa: BLE001
        return [], f"claim search failed ({type(exc).__name__})"''',
     '''    # Two queries, not one.
    #
    # The English sentence a vision model writes about a Bengali news card is a
    # paraphrase, and a paraphrase makes a poor search query - the same image
    # found four trusted outlets on one phrasing and one on another, which is
    # not a difference about the world. The headline as printed, in its own
    # script, is the query a person would actually type, and it reaches the
    # regional press that English paraphrase never will.
    #
    # Both run at once and the results are merged, so the second question is
    # free in wall-clock terms.
    queries = []
    q = " ".join(x for x in (claim, place) if x).strip()
    if len(q) >= 12:
        queries.append(q[:300])
    native = (native or "").strip()
    if len(native) >= 12:
        queries.append(native[:200])
    if not queries:
        return [], ""

    try:
        batches = await asyncio.gather(
            *(_serpapi_web(x) for x in queries), return_exceptions=True)
    except Exception as exc:             # noqa: BLE001
        return [], f"claim search failed ({type(exc).__name__})"

    items, seen = [], set()
    for b in batches:
        if isinstance(b, Exception):
            continue
        for e in b:
            if e.url in seen:
                continue
            seen.add(e.url)
            items.append(e)''',
     "evidence: claim search runs the native headline too")

# One outlet per domain. Three pages from the same newspaper is one newspaper
# reporting it, and counting it as three would let a single source clear a
# corroboration bar that exists precisely to stop that.
edit("app/evidence.py",
     '''    trusted = sorted(
        (e for e in items if e.credibility >= config.CREDIBILITY_FLOOR),
        key=lambda e: e.credibility, reverse=True,
    )[: config.CLAIM_KEEP]''',
     '''    ranked = sorted(
        (e for e in items if e.credibility >= config.CREDIBILITY_FLOOR),
        key=lambda e: e.credibility, reverse=True)
    trusted, domains = [], set()
    for e in ranked:
        if e.domain in domains:
            continue
        domains.add(e.domain)
        trusted.append(e)
        if len(trusted) >= config.CLAIM_KEEP:
            break''',
     "evidence: one page per outlet")

edit("app/pipeline.py",
     '''        ev.search_claim(read.claimed_event or read.caption_text[:200],
                        read.claimed_place or ""),''',
     '''        ev.search_claim(read.claimed_event or read.caption_text[:200],
                        read.claimed_place or "",
                        native=read.caption_text or ""),''',
     "pipeline: pass the native headline to the claim search")

# asyncio is used by the new gather; make sure it is imported.
s = (ROOT / "app/evidence.py").read_text()
if not re.search(r"^import asyncio$", s, re.M):
    s = s.replace("import httpx", "import asyncio\nimport httpx", 1)
    (ROOT / "app/evidence.py").write_text(s)
    print("  ok    evidence: import asyncio")
else:
    print("  skip  evidence: import asyncio (already there)")

print("done")
