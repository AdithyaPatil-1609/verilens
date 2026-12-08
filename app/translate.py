"""Sarvam AI - put the explanation into the user's own language.

Endpoint:  POST https://api.sarvam.ai/translate
Header:    api-subscription-key: <key>
Body:      {input, source_language_code, target_language_code, model}

Sarvam also gives us /text-lid for language identification, which we use as a
cross-check on what Qwen reported.

If the key is missing or the call fails we return English. An explanation in
English is worse than one in Marathi, but it is far better than an error page.
"""

from typing import Optional, Tuple

from . import config

# Sarvam's supported codes. Anything else falls back to English.
SUPPORTED = {
    "hi-IN", "bn-IN", "gu-IN", "kn-IN", "ml-IN", "mr-IN", "od-IN",
    "pa-IN", "ta-IN", "te-IN", "en-IN", "as-IN", "brx-IN", "doi-IN",
    "kok-IN", "ks-IN", "mai-IN", "mni-IN", "ne-IN", "sa-IN", "sat-IN",
    "sd-IN", "ur-IN",
}
MAX_CHARS = 950          # the endpoint caps input; stay well under it


def _headers() -> dict:
    return {
        "api-subscription-key": config.SARVAM_API_KEY,
        "Content-Type": "application/json",
    }


async def to_language(text: str, target: str) -> Tuple[str, Optional[str]]:
    """Returns (translated_text, degraded_note)."""
    if not text.strip():
        return "", None
    if not config.SARVAM_API_KEY:
        return "", "sarvam: no SARVAM_API_KEY, explanation stays in English"
    if target == "en-IN" or target not in SUPPORTED:
        return "", None                      # nothing to do

    import httpx
    payload = {
        "input": text[:MAX_CHARS],
        "source_language_code": "en-IN",
        "target_language_code": target,
        "model": config.SARVAM_MODEL,
    }
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            r = await client.post(f"{config.SARVAM_BASE}/translate",
                                  headers=_headers(), json=payload)
            if r.status_code >= 400:
                return "", f"sarvam: {r.status_code}"
            data = r.json()
        return (data.get("translated_text") or "").strip(), None
    except Exception as exc:                 # noqa: BLE001
        return "", f"sarvam: failed ({type(exc).__name__})"


async def identify(text: str) -> Optional[str]:
    """Sarvam /text-lid - a second opinion on the language, used only to correct
    Qwen when the two disagree and Qwen said plain English."""
    if not config.SARVAM_API_KEY or not text.strip():
        return None
    import httpx
    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            r = await client.post(f"{config.SARVAM_BASE}/text-lid",
                                  headers=_headers(),
                                  json={"input": text[:MAX_CHARS]})
            if r.status_code >= 400:
                return None
            return (r.json() or {}).get("language_code")
    except Exception:                        # noqa: BLE001
        return None
