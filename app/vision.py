"""Qwen2.5-VL via OpenRouter.

This one model replaces three things the old plan had: the OCR engine, the
language detector, and the image encoder. It reads the words printed inside the
screenshot (including Devanagari, Tamil and Bengali), works out the language,
and describes what the photograph actually shows - in a single call.

It is used twice in the pipeline:
  read_image()  - pull the caption and the scene out of the picture
  judge()       - decide, given the scene and the evidence we found
"""

import base64
import json
import re
from typing import List, Optional

from . import config
from .schemas import ImageRead, Evidence

_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


class QwenUnavailable(RuntimeError):
    pass


def _headers() -> dict:
    if not config.OPENROUTER_API_KEY:
        raise QwenUnavailable("OPENROUTER_API_KEY is not set")
    return {
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        # OpenRouter asks for these two; they are optional but polite.
        "HTTP-Referer": "https://verilens.local",
        "X-Title": "VeriLens",
    }


def _parse_json(text: str) -> dict:
    """Models wrap JSON in prose or code fences often enough that this is worth
    doing properly rather than trusting json.loads on the raw string."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {}


async def _chat(messages: List[dict], max_tokens: int = 900) -> str:
    import httpx
    payload = {
        "model": config.QWEN_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.1,
    }
    async with httpx.AsyncClient(timeout=config.REQUEST_TIMEOUT_S) as client:
        r = await client.post(
            f"{config.OPENROUTER_BASE}/chat/completions",
            headers=_headers(),
            json=payload,
        )
        if r.status_code >= 400:
            raise QwenUnavailable(f"OpenRouter {r.status_code}: {r.text[:300]}")
        data = r.json()
    return data["choices"][0]["message"]["content"]


def _data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"


READ_PROMPT = """You are looking at a screenshot of a social media post that someone \
has forwarded. Your job is only to READ it, not to judge whether it is true.

Return STRICT JSON with exactly these keys and nothing else:
{
  "caption_text":  "every word of text printed inside the image, exactly as written, in its own script",
  "language_code": "one of: en-IN, hi-IN, mr-IN, ta-IN, bn-IN, te-IN, gu-IN, kn-IN, ml-IN, pa-IN",
  "language_name": "the language in English, e.g. Marathi",
  "scene":         "what the PHOTOGRAPH itself shows, described plainly, ignoring the caption. Mention visible signage, clothing, vehicles, weather, architecture, language on signboards, and anything that hints at country or season.",
  "claimed_event": "what the caption claims is happening, in English, one sentence",
  "claimed_place": "the place the caption claims, in English, or null",
  "claimed_time":  "the time the caption claims, e.g. 'yesterday', 'today', '2026', or null",
  "notes":         "anything odd: watermarks, crop marks, a visible date, another outlet's logo"
}

If the caption is written in Latin letters but is really an Indian language \
(Hinglish, Manglish and so on), set language_code to that Indian language, not en-IN.
If there is no text in the image at all, set caption_text to "" and language_code to "en-IN"."""


JUDGE_PROMPT = """You are deciding whether a forwarded photo is being used out of context.

THE PHOTOGRAPH SHOWS:
{scene}

THE CAPTION CLAIMS:
{claim}
(place claimed: {place}; time claimed: {time})

WHAT A REVERSE IMAGE SEARCH FOUND - these are pages where this same photograph \
already appears, oldest first:
{evidence}

Decide between exactly three answers:

- OUT_OF_CONTEXT - the photograph is genuine but it does not belong to the event \
the caption describes. Typical signs: the earliest page is from years before the \
claimed date; the earliest page is about a different country, place or event; the \
scene contradicts the claim (wrong season, wrong language on signs, wrong vehicles).
- IN_CONTEXT - the photograph really does belong to the event the caption describes. \
The earliest credible page is about the same event at about the same time.
- INSUFFICIENT_EVIDENCE - there is not enough to decide. Use this when the evidence \
list is empty, when no page is from a source you would trust, or when the pages are \
about the photo but say nothing about when or where it was taken. Do not guess.

Return STRICT JSON only:
{{
  "verdict": "OUT_OF_CONTEXT" | "IN_CONTEXT" | "INSUFFICIENT_EVIDENCE",
  "confidence": 0.0 to 1.0,
  "reason": "one or two plain sentences a non-expert can understand. Name the source \
and the date you are relying on. Do NOT invent any source, date or fact that is not \
in the evidence list above.",
  "key_evidence_index": integer index into the evidence list, or null
}}"""


async def read_image(image_bytes: bytes, mime: str = "image/jpeg") -> ImageRead:
    """Step 1 - read the screenshot. OCR, language ID and scene description."""
    content = await _chat([{
        "role": "user",
        "content": [
            {"type": "text", "text": READ_PROMPT},
            {"type": "image_url", "image_url": {"url": _data_url(image_bytes, mime)}},
        ],
    }], max_tokens=800)

    d = _parse_json(content)
    return ImageRead(
        caption_text=(d.get("caption_text") or "").strip(),
        language_code=(d.get("language_code") or "en-IN").strip(),
        language_name=(d.get("language_name") or "English").strip(),
        scene=(d.get("scene") or "").strip(),
        claimed_event=(d.get("claimed_event") or "").strip(),
        claimed_place=d.get("claimed_place") or None,
        claimed_time=d.get("claimed_time") or None,
        notes=(d.get("notes") or "").strip(),
    )


def _format_evidence(items: List[Evidence]) -> str:
    if not items:
        return "(nothing found - the reverse image search returned no usable pages)"
    out = []
    for i, e in enumerate(items):
        out.append(
            f"[{i}] date: {e.published or 'unknown'} | site: {e.domain} "
            f"(trust {e.credibility:.2f})\n"
            f"     title: {e.title}\n"
            f"     text:  {(e.snippet or '')[:240]}"
        )
    return "\n".join(out)


async def judge(read: ImageRead, evidence: List[Evidence]) -> dict:
    """Step 4 - decide, using the scene and the evidence. Qwen reasons; the
    pipeline then applies a hard guard on top (see pipeline.decide)."""
    prompt = JUDGE_PROMPT.format(
        scene=read.scene or "(not described)",
        claim=read.claimed_event or read.caption_text or "(no caption found)",
        place=read.claimed_place or "not stated",
        time=read.claimed_time or "not stated",
        evidence=_format_evidence(evidence),
    )
    content = await _chat([{"role": "user", "content": prompt}], max_tokens=500)
    d = _parse_json(content)

    verdict = d.get("verdict")
    if verdict not in ("IN_CONTEXT", "OUT_OF_CONTEXT", "INSUFFICIENT_EVIDENCE"):
        verdict = "INSUFFICIENT_EVIDENCE"
    try:
        conf = float(d.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    idx = d.get("key_evidence_index")
    if not isinstance(idx, int) or not (0 <= idx < len(evidence)):
        idx = None

    return {
        "verdict": verdict,
        "confidence": max(0.0, min(1.0, conf)),
        "reason": (d.get("reason") or "").strip(),
        "key_evidence_index": idx,
    }
