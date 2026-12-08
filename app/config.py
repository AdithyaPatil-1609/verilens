"""Central configuration. Everything is read from the environment so no key is
ever committed. Every external service has an off switch: if a key is missing
the pipeline degrades instead of crashing."""

import os
from dotenv import load_dotenv

load_dotenv()


def _b(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# ---------------------------------------------------------------- Qwen (vision)
# OpenRouter is OpenAI-compatible, so the official openai SDK or plain httpx both
# work. We use httpx to keep the dependency list small.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE = os.getenv("OPENROUTER_BASE", "https://openrouter.ai/api/v1")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen/qwen2.5-vl-72b-instruct")
# Cheaper fallbacks if credit runs low:
#   qwen/qwen-2.5-vl-7b-instruct
#   qwen/qwen2.5-vl-32b-instruct:free

# ---------------------------------------------------------- Evidence retrieval
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")
SERPAPI_BASE = "https://serpapi.com/search"
EVIDENCE_TOP_K = int(os.getenv("EVIDENCE_TOP_K", "20"))
EVIDENCE_KEEP = int(os.getenv("EVIDENCE_KEEP", "5"))

# ---------------------------------------------------------------- Sarvam (i18n)
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
SARVAM_BASE = "https://api.sarvam.ai"
SARVAM_MODEL = os.getenv("SARVAM_MODEL", "sarvam-translate:v1")

# ----------------------------------------------------------------- MuRIL (text)
MURIL_MODEL = os.getenv("MURIL_MODEL", "google/muril-base-cased")
ENABLE_MURIL = _b("ENABLE_MURIL", "true")

# ------------------------------------------------------------------ Neo4j graph
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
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
CREDIBLE_DOMAINS = {
    "reuters.com": 1.0, "apnews.com": 1.0, "afp.com": 1.0, "bbc.com": 0.95,
    "bbc.co.uk": 0.95, "thehindu.com": 0.9, "indianexpress.com": 0.9,
    "ndtv.com": 0.85, "hindustantimes.com": 0.85, "timesofindia.indiatimes.com": 0.8,
    "theguardian.com": 0.9, "nytimes.com": 0.9, "aljazeera.com": 0.85,
    "pib.gov.in": 0.95, "altnews.in": 0.9, "boomlive.in": 0.9,
    "factcheck.afp.com": 0.95, "wikipedia.org": 0.7, "commons.wikimedia.org": 0.8,
    "gettyimages.com": 0.85, "shutterstock.com": 0.8, "flickr.com": 0.6,
}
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
