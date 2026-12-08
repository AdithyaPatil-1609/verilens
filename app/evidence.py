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

import re
from datetime import datetime
from typing import List, Optional, Tuple
from urllib.parse import urlparse

from . import config
from .schemas import Evidence

_DATE_PATTERNS = [
    (re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b"), "%Y-%m-%d"),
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
                if fmt == "%Y-%m-%d":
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


async def search(image_url: Optional[str], caption: str = "") -> Tuple[List[Evidence], List[str]]:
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


def rank(items: List[Evidence], keep: Optional[int] = None) -> List[Evidence]:
    keep = keep or config.EVIDENCE_KEEP
    for e in items:
        e.score = 0.55 * e.similarity + 0.45 * e.credibility
    return sorted(items, key=lambda e: e.score, reverse=True)[:keep]


def earliest_credible(items: List[Evidence]) -> Optional[Evidence]:
    """The oldest page we are willing to trust. This is the single most important
    rule in the project: the viral copy usually out-ranks the original, so we
    rank by trust first and then take the earliest, never the most popular."""
    dated = [e for e in items
             if e.published and e.credibility >= config.CREDIBILITY_FLOOR]
    if not dated:
        return None
    return sorted(dated, key=lambda e: e.published)[0]
