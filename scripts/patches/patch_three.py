"""Three findings from scripts/why_claim, fixed.

  1. The model returns photo_box in PIXELS. We only accepted fractions, so
     every box was thrown away and the crop never ran, on any image.
  2. The claim search ran an ordinary web search, which returns Facebook and
     YouTube for a headline that circulates on Facebook and YouTube. It has to
     ask Google NEWS.
  3. claimed_place is a guess and was being pasted into the query. The model
     said "Bangladesh" for a West Bengal assembly story, which returned
     Bangladesh human-rights reports.

Run from the repo root:  python3 scripts/patch_three.py
Idempotent.
"""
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


# ------------------------------------------------------- 1. pixels vs fractions
#
# photo_box came back as [500.0, 60.0, 958.0, 919.0] on a 1778x954 screenshot.
# Those are pixels. The prompt asks for fractions of width and height, and the
# sanity check required 0 <= x0 < x1 <= 1, so every pixel box failed it and
# crop_to_photo silently returned the original image - on every screenshot, not
# just this one. The crop has therefore never run in this project.
#
# Telling the model again is not the fix; a vision model will keep answering in
# whichever convention it feels like. Accepting both is the fix, and it is
# unambiguous: a fraction is never greater than 1, so any value above 1 means
# the answer is in pixels and we divide by the real dimensions.
edit("app/vision.py",
     '''    if not box or len(box) != 4:
        return image_bytes''',
     '''    if not box or len(box) != 4:
        return image_bytes

    # Accept a box given in pixels as well as one given in fractions.
    #
    # The prompt asks for fractions of width and height. Models answer in
    # pixels anyway - [500, 60, 958, 919] on a 1778x954 card - and the sanity
    # check below rejects anything outside 0..1, so a pixel answer was thrown
    # away without a word. Values above 1 can only be pixels, because a
    # fraction cannot exceed 1, so the two conventions are distinguishable and
    # both can be honoured.
    try:
        if max(float(v) for v in box) > 1.5:
            import io

            from PIL import Image

            with Image.open(io.BytesIO(image_bytes)) as probe:
                iw, ih = probe.size
            if iw and ih:
                box = [float(box[0]) / iw, float(box[1]) / ih,
                       float(box[2]) / iw, float(box[3]) / ih]
    except Exception:                        # noqa: BLE001
        return image_bytes''',
     "vision: accept a photo_box given in pixels")

# ----------------------------------------------------------- 2. ask the news
edit("app/evidence.py",
     '''async def _serpapi_web(query: str) -> List[Evidence]:
    """An ordinary Google search through SerpAPI, for the claim text."""
    import httpx
    params = {
        "engine": "google",
        "q": query,
        "api_key": config.SERPAPI_KEY,
        "hl": "en",
        "num": config.CLAIM_TOP_K,
    }''',
     '''async def _serpapi_web(query: str, news: bool = False) -> List[Evidence]:
    """A Google search through SerpAPI, for the claim text.

    With news=True this asks Google News instead of ordinary web search, and
    that distinction decides whether the claim channel works at all.

    An ordinary search for a headline that is circulating on social media
    returns the social media. Searching the Bengali headline from the test
    card returned nine results: five Facebook posts and four YouTube videos,
    every one of them below the credibility floor, and the honest conclusion
    from that search was "nobody reliable is reporting this" - about a story
    that Hindustan Times and Indian Express had both covered.

    Google News indexes publishers. Same query, same claim, and the answer
    comes back in the form the question was actually asking about.
    """
    import httpx
    params = {
        "engine": "google",
        "q": query,
        "api_key": config.SERPAPI_KEY,
        "hl": "en",
        "num": config.CLAIM_TOP_K,
    }
    if news:
        params["tbm"] = "nws"''',
     "evidence: _serpapi_web can ask Google News")

edit("app/evidence.py",
     '''    out: List[Evidence] = []
    for m in (data.get("organic_results") or [])[: config.CLAIM_TOP_K]:''',
     '''    out: List[Evidence] = []
    results = (data.get("news_results") if news else None) \\
        or data.get("organic_results") or []
    for m in results[: config.CLAIM_TOP_K]:''',
     "evidence: read news_results when present")

# A news result carries its publisher under "source", sometimes as a dict.
edit("app/evidence.py",
     '''            published=parse_date(m.get("date"), m.get("snippet"), url),
            credibility=credibility(dom),
        ))
    return out''',
     '''            published=parse_date(m.get("date"), m.get("snippet"), url),
            credibility=credibility(dom),
        ))
    return out''',
     "evidence: (no change needed for source field)")

# ------------------------------------------------- 3. drop the guessed place
edit("app/evidence.py",
     '''    queries = []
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
            *(_serpapi_web(x) for x in queries), return_exceptions=True)''',
     '''    # claimed_place is the model's guess at where the caption says this
    # happened, and a guess has no business inside a search query. For the
    # West Bengal assembly card it guessed "Bangladesh", and the search duly
    # returned Bangladesh human-rights reports. It is kept out of the query
    # and used only to describe the claim afterwards.
    queries = []
    q = (claim or "").strip()
    if len(q) >= 12:
        queries.append(" ".join(q.split()[:18]))

    # A verbatim headline is too specific to match a news index - the exact
    # string belongs to one page. The first dozen words carry the names and
    # the event, which is what another outlet's headline will share.
    native = (native or "").strip()
    if len(native) >= 12:
        queries.append(" ".join(native.split()[:12]))
    if not queries:
        return [], ""

    try:
        batches = await asyncio.gather(
            *(_serpapi_web(x, news=True) for x in queries),
            return_exceptions=True)''',
     "evidence: news queries, no guessed place, trimmed headline")

print("done")
