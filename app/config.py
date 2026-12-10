"""Central configuration. Everything is read from the environment so no key is
ever committed. Every external service has an off switch: if a key is missing
the pipeline degrades instead of crashing."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Read .env first, then let .env.local override it. Two files because that is
# the convention a lot of tooling uses, and because it is otherwise very easy
# to put a key in one and spend twenty minutes wondering why the app cannot
# see it. Whichever you edit, it is picked up.
_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env")

# .env.local overrides, but ONLY where it actually has a value. A bare
# "SERPAPI_KEY=" sitting in .env.local must not wipe out a real key in .env.
_local = _ROOT / ".env.local"
if _local.exists():
    for _line in _local.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _k, _, _v = _line.partition("=")
        _v = _v.strip().strip('"').strip("'")
        if _v:
            os.environ[_k.strip()] = _v


def env_files_loaded() -> list:
    """Which env files actually exist - used by scripts/check_setup.py."""
    return [f.name for f in (_ROOT / ".env", _ROOT / ".env.local") if f.exists()]


def _b(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# ---------------------------------------------------------------- Qwen (vision)
# OpenRouter is OpenAI-compatible, so the official openai SDK or plain httpx both
# work. We use httpx to keep the dependency list small.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE = os.getenv("OPENROUTER_BASE", "https://openrouter.ai/api/v1")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen/qwen2.5-vl-72b-instruct")

# Models to fall back to, in order, when the primary one is unavailable.
#
# OpenRouter routes to third-party providers, and a provider can rate-limit a
# popular model at any moment - we hit exactly that: "qwen2.5-vl-72b-instruct
# is temporarily rate-limited upstream", HTTP 429. Nothing was wrong with the
# request. Depending on one model means somebody else's traffic spike decides
# whether this project works, which is not a risk worth carrying into a live
# demonstration. The smaller models are the same family and read a caption out
# of a screenshot perfectly well.
#
# Slugs matter and are easy to get wrong. qwen2.5-vl-32b-instruct does not
# exist (404) and the 7B is spelled qwen-2.5, with a hyphen, unlike the 72B.
# Both of those were wrong here, so when the primary rate-limited there was
# nothing real to fall back to and the chain reported "every Qwen model
# failed" - a fallback that has never been exercised is not a fallback.
#
# The :free variant of the same 72B is listed separately on OpenRouter and
# draws from a different pool, so it is worth trying before dropping to the
# much smaller 7B.
QWEN_FALLBACKS = [m.strip() for m in os.getenv(
    "QWEN_FALLBACKS",
    "qwen/qwen3-vl-235b-a22b-instruct,"
    "qwen/qwen3-vl-30b-a3b-instruct,"
    "qwen/qwen3-vl-8b-instruct",
).split(",") if m.strip()]

# A 429 is usually brief, so wait and retry the same model once before
# dropping down to a smaller one.
QWEN_RETRY_SLEEP_S = float(os.getenv("QWEN_RETRY_SLEEP_S", "2.0"))

# How long one attempt at one model may take before we give up on it.
#
# httpx was given REQUEST_TIMEOUT_S (45s), which is the budget for the WHOLE
# check, so a single hung model could eat all of it and leave nothing for the
# other five stages. Measured on a Bengali news card, reading alone took 32.2
# of 56 seconds because the primary had to fail twice first. One attempt gets
# this much and no more; the chain then moves on.
QWEN_ATTEMPT_TIMEOUT_S = float(os.getenv("QWEN_ATTEMPT_TIMEOUT_S", "40"))

# The judging step is pure text - it reads the caption and the list of pages
# we retrieved and picks a verdict. It never sees the image. Sending that to
# the same 235-billion-parameter model we use for reading cost 13.3 seconds
# for a job a far smaller model does as well, so it gets its own model.
QWEN_JUDGE_MODEL = os.getenv("QWEN_JUDGE_MODEL",
                             "qwen/qwen3-vl-30b-a3b-instruct")

# How big an image the vision model is allowed to receive.
#
# Qwen-VL splits a picture into tiles and spends visual tokens on each, so cost
# and latency scale with PIXELS, not with how much we care about them. The
# Bengali test card is 1778x954 - about 1.7 million pixels of which the part we
# need is a headline and one photograph. Measured, reading it took 27 seconds
# on the small model and 52 on the large one.
#
# Shrinking the long edge to 1280 removes roughly half the pixels while leaving
# headline type comfortably legible, which is the only text we need read
# correctly. Raise it if a model starts misreading small print; the misread is
# the signal, not the file size.
QWEN_MAX_IMAGE_PX = int(os.getenv("QWEN_MAX_IMAGE_PX", "1280"))

# Screenshots arrive as PNG, which is lossless and large. The model is reading
# headline text, not inspecting compression artefacts, so JPEG at this quality
# costs nothing we need and cuts the upload several times over.
QWEN_JPEG_QUALITY = int(os.getenv("QWEN_JPEG_QUALITY", "85"))
# Cheaper fallbacks if credit runs low:
#   qwen/qwen-2.5-vl-7b-instruct
#   qwen/qwen2.5-vl-32b-instruct:free

# ---------------------------------------------------------- Evidence retrieval
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")
SERPAPI_BASE = "https://serpapi.com/search"
EVIDENCE_TOP_K = int(os.getenv("EVIDENCE_TOP_K", "20"))
EVIDENCE_KEEP = int(os.getenv("EVIDENCE_KEEP", "5"))

# Searching the CLAIM as text, separately from searching the photograph.
#
# A reverse image search answers "where did this photo come from". It cannot
# answer "is this story true", because the words are not in the photograph.
# So we also put the claim through an ordinary web search and look for credible
# outlets reporting it. A claim that nobody reputable is carrying, attached to
# a photograph from years ago, is a much stronger signal than either on its own.
#
# This doubles the searches per check, and SerpAPI's free tier is 100 a month,
# so it has its own off switch.
ENABLE_CLAIM_SEARCH = os.getenv("ENABLE_CLAIM_SEARCH", "true").strip().lower() \
    in ("1", "true", "yes", "on")
CLAIM_TOP_K = int(os.getenv("CLAIM_TOP_K", "10"))
CLAIM_KEEP = int(os.getenv("CLAIM_KEEP", "4"))

# How many trusted outlets must independently report the claim before the
# claim channel is allowed to decide on its own.
#
# This system asks two separate questions: where did this PHOTOGRAPH come
# from, and is anyone credible reporting this CLAIM. The photograph is the
# stronger evidence, so it answers first. But when it is silent - no page we
# checked carried the same picture, so there is no older copy and no date -
# answering "not sure" throws away the other half of what we retrieved. A real
# Bengali assembly report was called "Not sure" while four outlets we trust,
# Hindustan Times and Indian Express among them, were carrying the same story.
#
# One outlet is not corroboration; it can be the same wire copy. Two
# independent ones is the floor a newsroom uses, so it is the floor here.
CLAIM_CORROBORATION_MIN = int(os.getenv("CLAIM_CORROBORATION_MIN", "2"))

# A verdict reached on the claim alone is weaker than one that traced the
# photograph, and the number must say so. It can never read as certain.
CLAIM_ONLY_CONFIDENCE_CAP = float(os.getenv("CLAIM_ONLY_CONFIDENCE_CAP", "0.7"))

# ---------------------------------------------------------------- Sarvam (i18n)
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
SARVAM_BASE = "https://api.sarvam.ai"
SARVAM_MODEL = os.getenv("SARVAM_MODEL", "sarvam-translate:v1")

# ----------------------------------------------------------------- MuRIL (text)
MURIL_MODEL = os.getenv("MURIL_MODEL", "google/muril-base-cased")
ENABLE_MURIL = _b("ENABLE_MURIL", "true")

# ------------------------------------------------------------------ Neo4j graph
NEO4J_URI = os.getenv("NEO4J_URI", "")
# Aura's downloaded credentials file writes NEO4J_USERNAME; accept both.
NEO4J_USER = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME") or "neo4j"
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
ENABLE_GRAPH = _b("ENABLE_GRAPH", "true") and bool(NEO4J_URI)

# ------------------------------------------------------------------- behaviour
# DEMO_MODE: answer from fixtures/demo_cases.json when the image matches a known
# demo sample. This is the safety net for the review - it means the demo works
# even if the Wi-Fi dies or an API key runs out of credit mid-presentation.
DEMO_MODE = _b("DEMO_MODE", "true")
HARD_TIMEOUT_S = float(os.getenv("HARD_TIMEOUT_S", "25"))
REQUEST_TIMEOUT_S = float(os.getenv("REQUEST_TIMEOUT_S", "45"))

# Domains we treat as credible sources of original context. Published on purpose
# so the judgement is auditable rather than hidden - see the report.
# How much we trust a domain to have published a photograph at the date it
# claims. This is a judgement, not a fact, so it is in one place where it can be
# defended, argued with and changed - rather than scattered through the code.
#
#   0.9-1.0  wire services and fact-checkers: their business is being first and
#            being right, and they date and caption their own photographs
#   0.8-0.9  established national outlets with a corrections policy
#   0.7-0.8  stock libraries and reference sites: well dated, sometimes reused
#   0.5-0.7  local and regional outlets
#   0.15-0.3 platforms that host what other people upload. A photograph's
#            appearance here says nothing about where it came from, and this is
#            exactly where recycled photographs spread, so they must sit below
#            CREDIBILITY_FLOOR and never win the earliest-source comparison.
CREDIBLE_DOMAINS = {
    # wire services
    "reuters.com": 1.0, "apnews.com": 1.0, "afp.com": 1.0, "ap.org": 0.95,
    "pti.in": 0.9, "aninews.in": 0.8,

    # fact-checkers
    "altnews.in": 0.9, "boomlive.in": 0.9, "factcheck.afp.com": 0.95,
    "fullfact.org": 0.9, "snopes.com": 0.85, "politifact.com": 0.85,
    "factcheck.org": 0.9, "thequint.com": 0.8, "factly.in": 0.85,
    "vishvasnews.com": 0.8, "newschecker.in": 0.8,

    # international outlets
    "bbc.com": 0.95, "bbc.co.uk": 0.95, "theguardian.com": 0.9,
    "nytimes.com": 0.9, "washingtonpost.com": 0.9, "aljazeera.com": 0.85,
    "cnn.com": 0.8, "npr.org": 0.85, "dw.com": 0.85, "france24.com": 0.85,
    "cbsnews.com": 0.8, "nbcnews.com": 0.8, "abcnews.go.com": 0.8,
    "latimes.com": 0.8, "ft.com": 0.9, "economist.com": 0.9,

    # Indian outlets
    "thehindu.com": 0.9, "indianexpress.com": 0.9, "ndtv.com": 0.85,
    "hindustantimes.com": 0.85, "timesofindia.indiatimes.com": 0.8,
    "scroll.in": 0.8, "thewire.in": 0.8, "deccanherald.com": 0.8,
    "livemint.com": 0.8, "business-standard.com": 0.8, "news18.com": 0.75,
    "indiatoday.in": 0.75, "firstpost.com": 0.75, "telegraphindia.com": 0.8,
    "newindianexpress.com": 0.8, "deccanchronicle.com": 0.75,
    "thenewsminute.com": 0.75, "prajavani.net": 0.75, "vijaykarnataka.com": 0.7,

    # Indian-language press
    #
    # Bengali
    "anandabazar.com": 0.8, "bartamanpatrika.com": 0.7, "eisamay.com": 0.75,
    "sangbadpratidin.in": 0.7, "aajkaal.in": 0.7, "tv9bangla.com": 0.7,
    "abplive.com": 0.7, "zeenews.india.com": 0.65,
    # Hindi
    "jagran.com": 0.75, "bhaskar.com": 0.75, "amarujala.com": 0.75,
    "livehindustan.com": 0.75, "aajtak.in": 0.7, "ndtv.in": 0.8,
    "navbharattimes.indiatimes.com": 0.75,
    # Marathi
    "loksatta.com": 0.8, "maharashtratimes.com": 0.75, "esakal.com": 0.75,
    "lokmat.com": 0.7,
    # Tamil
    "thehindutamil.in": 0.85, "dinamani.com": 0.75, "dinamalar.com": 0.7,
    "vikatan.com": 0.7,
    # Telugu
    "eenadu.net": 0.75, "sakshi.com": 0.7, "ntnews.com": 0.7,
    # Malayalam
    "manoramaonline.com": 0.8, "mathrubhumi.com": 0.8, "madhyamam.com": 0.7,
    # Kannada
    "udayavani.com": 0.7, "vijayavani.net": 0.65,
    # Gujarati
    "divyabhaskar.co.in": 0.75, "gujaratsamachar.com": 0.7, "sandesh.com": 0.7,
    # Punjabi
    "jagbani.punjabkesari.in": 0.7, "ajitjalandhar.com": 0.7,
    # national English, previously missing
    "theprint.in": 0.8, "thefederal.com": 0.75,

    # government and reference
    "pib.gov.in": 0.95, "wikipedia.org": 0.7, "commons.wikimedia.org": 0.8,

    # stock libraries - well dated, but the same photo is licensed many times
    "gettyimages.com": 0.85, "shutterstock.com": 0.8, "alamy.com": 0.8,
    "apimages.com": 0.9, "istockphoto.com": 0.75, "flickr.com": 0.6,
    "unsplash.com": 0.6, "pexels.com": 0.6,

    # user-upload platforms: deliberately below CREDIBILITY_FLOOR
    "youtube.com": 0.2, "facebook.com": 0.15, "x.com": 0.15,
    "twitter.com": 0.15, "instagram.com": 0.15, "reddit.com": 0.2,
    "pinterest.com": 0.15, "tiktok.com": 0.15, "quora.com": 0.2,
    "medium.com": 0.3, "blogspot.com": 0.2, "wordpress.com": 0.25,
}

# Reading a publication date off the page itself (app/evidence.py).
# Only undated pages at or above CREDIBILITY_FLOOR are fetched, in parallel.
# The address the outside world can reach this app on. The reverse image
# search API fetches the uploaded photo over the internet, so it cannot see
# localhost - without a tunnel address here every verdict degrades to
# INSUFFICIENT_EVIDENCE and the project looks broken when it is not.
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")

DATE_FETCH_LIMIT = int(os.getenv("DATE_FETCH_LIMIT", "6"))
DATE_FETCH_TIMEOUT_S = float(os.getenv("DATE_FETCH_TIMEOUT_S", "5"))

# Confirming a candidate page really carries the SAME photograph.
# SAME_PHOTO_BITS is a Hamming distance on the 64-bit perceptual hash. Around
# 8 tolerates resizing, re-compression and the quality loss of being forwarded
# repeatedly, while still separating two different photographs of the same
# person - which is exactly the confusion that produced a confident wrong
# answer before this check existed.
PHOTO_VERIFY_LIMIT = int(os.getenv("PHOTO_VERIFY_LIMIT", "6"))
SAME_PHOTO_BITS = int(os.getenv("SAME_PHOTO_BITS", "12"))

# How recent an "earliest publication" has to be before the out-of-context
# accusation stops making sense. A photo whose first known appearance is
# within this many days has no older story to have been taken from.
RECENT_PHOTO_DAYS = int(os.getenv("RECENT_PHOTO_DAYS", "2"))
DEFAULT_CREDIBILITY = 0.35
CREDIBILITY_FLOOR = float(os.getenv("CREDIBILITY_FLOOR", "0.5"))


def status() -> dict:
    """What is actually wired up. Shown on the UI so you always know, during the
    demo, which parts are live and which are degraded."""
    return {
        "qwen": bool(OPENROUTER_API_KEY),
        "search": bool(SERPAPI_KEY),
        "sarvam": bool(SARVAM_API_KEY),
        "muril": ENABLE_MURIL,
        "graph": ENABLE_GRAPH,
        "demo_mode": DEMO_MODE,
    }
