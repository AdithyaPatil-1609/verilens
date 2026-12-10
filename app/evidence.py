"""Step 3 - find where the photograph already appears on the internet.

The provider sits behind an interface on purpose. SerpAPI's free trial is small,
and if it runs out the night before the review you can swap the provider without
touching the rest of the pipeline.

Ranking rule, in plain words:
  1. score every page by  0.55 * image/text match  +  0.45 * how much we trust the site
  2. keep the best few
  3. among the ones we trust, pick the OLDEST - because the popular copy is
     usually the lie, and the earliest credible publication is the real origin.
"""

import asyncio
import re
from datetime import datetime
from typing import List, Optional, Tuple
from urllib.parse import urlparse

from . import config
from .schemas import Evidence

_DATE_PATTERNS = [
    # (?!\d) not \b at the end: an ISO timestamp is 2024-04-03T10:22:00Z, and
    # there is no word boundary between the "3" and the "T", so \b would miss
    # every single date emitted by a CMS.
    (re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})(?!\d)"), "%Y-%m-%d"),
    # news URLs bury the date in the path: /2024/04/15/story-slug
    (re.compile(r"/(20\d{2})/(\d{2})/(\d{2})(?:/|\b)"), "%Y-%m-%d"),
    (re.compile(r"/(20\d{2})/(\d{2})/"), "%Y-%m"),
    (re.compile(r"\b(\d{2})/(\d{2})/(20\d{2})\b"), "%d/%m/%Y"),
    (re.compile(r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+(20\d{2})\b", re.I), None),
    (re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+(\d{1,2}),?\s+(20\d{2})\b", re.I), None),
]
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def domain_of(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def credibility(domain: str) -> float:
    if not domain:
        return config.DEFAULT_CREDIBILITY
    if domain in config.CREDIBLE_DOMAINS:
        return config.CREDIBLE_DOMAINS[domain]
    # a known outlet on a country sub-domain, e.g. in.reuters.com
    for known, score in config.CREDIBLE_DOMAINS.items():
        if domain.endswith("." + known):
            return score * 0.95
    if domain.endswith(".gov.in") or domain.endswith(".nic.in"):
        return 0.9
    if domain.endswith(".ac.in") or domain.endswith(".edu"):
        return 0.75
    return config.DEFAULT_CREDIBILITY


def parse_date(*texts: Optional[str]) -> Optional[str]:
    """Pull the first plausible publication date out of whatever text we have."""
    for text in texts:
        if not text:
            continue
        for pat, fmt in _DATE_PATTERNS:
            m = pat.search(text)
            if not m:
                continue
            try:
                if fmt == "%Y-%m":
                    y, mo, d = m.group(1), m.group(2), "01"
                elif fmt == "%Y-%m-%d":
                    y, mo, d = m.group(1), m.group(2), m.group(3)
                elif fmt == "%d/%m/%Y":
                    d, mo, y = m.group(1), m.group(2), m.group(3)
                elif m.group(1).isdigit():            # 5 Jan 2019
                    d, mo, y = m.group(1), _MONTHS[m.group(2)[:3].lower()], m.group(3)
                else:                                  # Jan 5, 2019
                    mo, d, y = _MONTHS[m.group(1)[:3].lower()], m.group(2), m.group(3)
                dt = datetime(int(y), int(mo), int(d))
                if 2000 <= dt.year <= datetime.now().year:
                    return dt.strftime("%Y-%m-%d")
            except (ValueError, KeyError):
                continue
    return None


# Where a web page states its own publication date. Checked in order; the first
# that parses wins. Nearly every news CMS emits at least one of these.
_PAGE_DATE_PATTERNS = [
    re.compile(r'"datePublished"\s*:\s*"([^"]{8,40})"', re.I),
    re.compile(r'property=["\']article:published_time["\']\s+content=["\']([^"\']{8,40})["\']', re.I),
    re.compile(r'content=["\']([^"\']{8,40})["\']\s+property=["\']article:published_time["\']', re.I),
    re.compile(r'name=["\'](?:pubdate|publish-date|publication_date|date)["\']\s+content=["\']([^"\']{8,40})["\']', re.I),
    re.compile(r'<time[^>]+datetime=["\']([^"\']{8,40})["\']', re.I),
]


_OG_IMAGE_PATTERNS = [
    re.compile(r'property=["\']og:image["\']\s+content=["\']([^"\']{8,600})["\']', re.I),
    re.compile(r'content=["\']([^"\']{8,600})["\']\s+property=["\']og:image["\']', re.I),
    re.compile(r'name=["\']twitter:image["\']\s+content=["\']([^"\']{8,600})["\']', re.I),
]


def image_from_html(html: str, base: str = "") -> Optional[str]:
    """The main photograph a page declares for itself, via og:image."""
    from urllib.parse import urljoin
    for pat in _OG_IMAGE_PATTERNS:
        m = pat.search(html)
        if m:
            u = m.group(1).strip().replace("&amp;", "&")
            if u.startswith("//"):
                u = "https:" + u
            elif u.startswith("/") and base:
                u = urljoin(base, u)
            if u.startswith("http"):
                return u
    return None


def date_from_html(html: str) -> Optional[str]:
    """Pull a publication date out of a page's own metadata."""
    for pat in _PAGE_DATE_PATTERNS:
        m = pat.search(html)
        if m:
            got = parse_date(m.group(1))
            if got:
                return got
    return None


async def enrich_dates(items: List[Evidence]) -> int:
    """Fetch the undated pages that could actually change the verdict and read
    their publication date.

    Google Lens returns a title, a link and a thumbnail - almost never a date.
    Without a date the earliest-credible rule can never fire and every answer
    collapses to INSUFFICIENT_EVIDENCE, which is the single most common way
    this project looks broken when it is not.

    Only pages we would actually trust are fetched, and only the undated ones,
    because a page below the credibility floor cannot win the earliest-source
    comparison however old it turns out to be. That keeps this to a handful of
    parallel requests rather than a crawl.
    """
    import httpx

    targets = sorted(
        (e for e in items
         if (not e.published or not e.page_image)
         and e.credibility >= config.CREDIBILITY_FLOOR),
        key=lambda e: e.credibility, reverse=True,
    )[: config.DATE_FETCH_LIMIT]
    if not targets:
        return 0

    headers = {"User-Agent": "Mozilla/5.0 (compatible; VeriLens/1.0; mini-project)"}

    async with httpx.AsyncClient(timeout=config.DATE_FETCH_TIMEOUT_S,
                                 follow_redirects=True, headers=headers) as client:
        async def one(e: Evidence) -> None:
            try:
                r = await client.get(e.url)
                if r.status_code == 200:
                    head = r.text[:80_000]
                    e.published = date_from_html(head)
                    e.page_image = image_from_html(head, e.url)
            except Exception:                    # noqa: BLE001
                pass                             # an undated page is not an error

        await asyncio.gather(*(one(e) for e in targets))

    return sum(1 for e in targets if e.published)


async def verify_photos(query_bytes: bytes, items: List[Evidence],
                        query_phash: str = "") -> int:
    """Check which pages carry the SAME photograph, not just a similar one.

    This is the fix for the worst failure this project had. Google Lens returns
    "visual matches", and that includes different photographs of the same
    subject. A BBC story published today used a photo of a politician; Lens
    also returned two October articles about the same politician, with
    different pictures. The oldest of those won the earliest-source rule, and
    VeriLens announced with 100% confidence that today's genuine photograph had
    been recycled. The evidence was real, the dates were real, and the
    conclusion was completely wrong - because nothing had ever checked that the
    "original" was the same picture.

    So: download what each candidate page declares as its own main image,
    perceptually hash it, and compare against the photograph we were asked
    about. Same picture, or not. A page that fails the check can still be
    shown as context, but it can no longer be called the origin.

    Returns how many pages were confirmed to carry the same photograph.
    """
    import asyncio
    import httpx

    from . import imagematch

    # Prefer Google's own thumbnail of the image it matched on that page.
    #
    # og:image is the wrong thing to compare against: it is the publisher's
    # social card, often a different crop, and on a section page like
    # "Europe | Latest News" it is just the outlet's logo. Comparing against it
    # marked genuine matches as different photographs at distance 26-30, which
    # is essentially noise. The Lens thumbnail IS the matched image, so it is
    # the only fair comparison; og:image stays as a fallback.
    targets = [e for e in items
               if (e.thumbnail or e.page_image)
               and e.credibility >= config.CREDIBILITY_FLOOR
               ][: config.PHOTO_VERIFY_LIMIT]
    if not targets or not query_bytes:
        return 0

    headers = {"User-Agent": "Mozilla/5.0 (compatible; VeriLens/1.0; mini-project)"}

    async with httpx.AsyncClient(timeout=config.DATE_FETCH_TIMEOUT_S,
                                 follow_redirects=True, headers=headers) as client:
        async def one(e: Evidence) -> None:
            try:
                r = await client.get(e.thumbnail or e.page_image)
                if r.status_code != 200 or len(r.content) < 1000:
                    return
                # Keypoint matching is CPU work, so keep it off the event
                # loop or it serialises every other candidate.
                same, detail = await asyncio.to_thread(
                    imagematch.compare_or_hash, query_bytes, r.content,
                    query_phash, config.SAME_PHOTO_BITS)
                e.same_photo = same
                e.match_detail = detail
            except Exception:                 # noqa: BLE001
                pass                          # unverified, not disproved

        await asyncio.gather(*(one(e) for e in targets))

    return sum(1 for e in targets if e.same_photo)


async def _serpapi_lens(image_url: str) -> List[Evidence]:
    """Google Lens via SerpAPI. Needs a publicly reachable image URL."""
    import httpx
    params = {
        "engine": "google_lens",
        "url": image_url,
        "api_key": config.SERPAPI_KEY,
        "hl": "en",
    }
    async with httpx.AsyncClient(timeout=config.REQUEST_TIMEOUT_S) as client:
        r = await client.get(config.SERPAPI_BASE, params=params)
        r.raise_for_status()
        data = r.json()

    out: List[Evidence] = []
    for m in (data.get("visual_matches") or [])[: config.EVIDENCE_TOP_K]:
        url = m.get("link") or ""
        dom = domain_of(url)
        out.append(Evidence(
            title=m.get("title") or "",
            url=url,
            domain=dom,
            snippet=m.get("snippet") or m.get("source") or "",
            published=parse_date(m.get("date"), m.get("title"), m.get("snippet"), url),
            thumbnail=m.get("thumbnail"),
            credibility=credibility(dom),
        ))
    return out


async def _serpapi_web(query: str, news: bool = False) -> List[Evidence]:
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
        params["tbm"] = "nws"
    async with httpx.AsyncClient(timeout=config.REQUEST_TIMEOUT_S) as client:
        r = await client.get(config.SERPAPI_BASE, params=params)
        r.raise_for_status()
        data = r.json()

    out: List[Evidence] = []
    results = (data.get("news_results") if news else None) \
        or data.get("organic_results") or []
    for m in results[: config.CLAIM_TOP_K]:
        url = m.get("link") or ""
        dom = domain_of(url)
        out.append(Evidence(
            title=m.get("title") or "",
            url=url,
            domain=dom,
            snippet=(m.get("snippet") or "")[:400],
            # a web result usually DOES carry a date, unlike a Lens match
            published=parse_date(m.get("date"), m.get("snippet"), url),
            credibility=credibility(dom),
        ))
    return out


async def search_claim(claim: str, place: str = "",
                       native: str = "") -> Tuple[List[Evidence], str]:
    """Is anybody credible actually reporting this?

    Returns (evidence, one-line note). Never raises.

    This is the half a reverse image search cannot do. The photograph tells you
    where the picture came from; it says nothing about whether the sentence
    attached to it describes something that happened. A flood photograph is a
    real flood photograph no matter which city the caption names.

    Deliberately conservative about what it concludes. Silence is not proof of
    falsehood - a genuine local event may simply not be covered in English, and
    a very recent one may not be indexed yet. So the note reports what was
    found, and the verdict rules never use absence of coverage on its own.
    """
    if not config.ENABLE_CLAIM_SEARCH:
        return [], ""
    if not config.SERPAPI_KEY:
        return [], ""

    # Two queries, not one.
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
    # claimed_place is the model's guess at where the caption says this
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
            return_exceptions=True)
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
            items.append(e)

    for e in items:
        e.score = e.credibility
    ranked = sorted(
        (e for e in items if e.credibility >= config.CREDIBILITY_FLOOR),
        key=lambda e: e.credibility, reverse=True)
    trusted, domains = [], set()
    for e in ranked:
        if e.domain in domains:
            continue
        domains.add(e.domain)
        trusted.append(e)
        if len(trusted) >= config.CLAIM_KEEP:
            break

    if not items:
        note = "No web results at all for this claim."
    elif not trusted:
        note = (f"{len(items)} pages mention this, but none from a source we "
                f"rate as reliable.")
    else:
        names = ", ".join(sorted({e.domain for e in trusted})[:3])
        note = f"Reported by {len(trusted)} source(s) we trust: {names}."

    return trusted, note


async def search(image_url: Optional[str], caption: str = "",
                 query_phash: str = "",
                 query_bytes: bytes = b"") -> Tuple[List[Evidence], List[str]]:
    """Returns (evidence, degraded_notes). Never raises - a search failure must
    degrade to INSUFFICIENT_EVIDENCE, not a 500 in the middle of a demo."""
    degraded: List[str] = []

    if not config.SERPAPI_KEY:
        return [], ["search: no SERPAPI_KEY, evidence step skipped"]
    if not image_url:
        return [], ["search: no public image URL to search with"]

    try:
        items = await _serpapi_lens(image_url)
    except Exception as exc:                      # noqa: BLE001 - demo safety
        return [], [f"search: failed ({type(exc).__name__})"]

    if not items:
        degraded.append("search: no visual matches returned")
        return items, degraded

    try:
        found = await enrich_dates(items)
        if not found and not any(e.published for e in items):
            degraded.append("search: no page stated a publication date")
    except Exception as exc:                      # noqa: BLE001 - demo safety
        degraded.append(f"search: date lookup failed ({type(exc).__name__})")

    # Which of those pages actually show this photograph?
    if query_bytes:
        try:
            same = await verify_photos(query_bytes, items, query_phash)
            diff = sum(1 for e in items if e.same_photo is False)
            if same or diff:
                degraded.append(f"photo match: {same} same, {diff} different")
            if diff and not same:
                degraded.append("search: every checked page had a DIFFERENT photo")
        except Exception as exc:                  # noqa: BLE001
            degraded.append(f"photo match: failed ({type(exc).__name__})")

    return items, degraded


def rank(items: List[Evidence], keep: Optional[int] = None) -> List[Evidence]:
    keep = keep or config.EVIDENCE_KEEP
    for e in items:
        e.score = 0.55 * e.similarity + 0.45 * e.credibility
    return sorted(items, key=lambda e: e.score, reverse=True)[:keep]


def earliest_credible(items: List[Evidence]) -> Optional[Evidence]:
    """The oldest page we are willing to trust that carries THIS photograph.

    Two rules, in order, and the order is the whole idea:

    1. It must be the same picture. A page showing a different photograph of
       the same person or place tells us nothing about where this one came
       from, however old and however reputable it is. Pages that failed the
       pHash check are excluded outright; pages we could not check are used
       only when nothing was verifiable at all.
    2. Among those, trust first, then oldest. The viral copy almost always
       out-ranks the original in search results, so popularity is the wrong
       signal - we take the earliest publication we are willing to believe.
    """
    dated = [e for e in items
             if e.published and e.credibility >= config.CREDIBILITY_FLOOR]
    if not dated:
        return None

    # Once ANY page is confirmed to carry this photograph, only confirmed
    # pages may decide where it came from.
    #
    # This is the rule that was missing. A Reuters article from September was
    # named as the origin of a photograph taken in December, purely because it
    # had a date and the BBC page that genuinely contained the picture - 97% of
    # its keypoints in geometric agreement - did not. An unverified page must
    # never outrank a verified one; a date is worthless if it belongs to a
    # different photograph.
    any_confirmed = any(e.same_photo is True for e in items)
    if any_confirmed:
        confirmed_dated = [e for e in dated if e.same_photo is True]
        if confirmed_dated:
            return sorted(confirmed_dated, key=lambda e: e.published)[0]
        # We know which pages hold the photo, but none of them say when.
        # That is honest ignorance, not evidence of recycling.
        return None

    # Nothing could be confirmed either way - no thumbnails, or the check
    # failed. Fall back to unchecked pages, never to ones we actively found to
    # hold a different photograph.
    unchecked = [e for e in dated if e.same_photo is None]
    if unchecked:
        return sorted(unchecked, key=lambda e: e.published)[0]
    return None
