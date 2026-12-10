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


# Which model actually answered, so the page can say so instead of implying
# the primary model was used when it was not.
LAST_MODEL_USED = ""

# The model that answered last time, per job.
#
# OpenRouter routes to third-party providers, and a provider can rate-limit a
# popular model for hours rather than seconds. Walking the chain from the top
# on every call means paying for a dead model twice - once for the attempt,
# once for the retry - on every single check. Measured on a Bengali news card
# that was a large part of a 32-second read.
#
# So once a model answers, the next call of the same job starts from it. The
# chain behind it is unchanged, so a model that dies mid-demo still falls
# through exactly as before; we just stop re-learning the same bad news.
# Reading and judging keep separate slots: judging runs on a deliberately
# smaller model and must never become the model that reads screenshots.
_STICKY: dict = {}

# Worth another attempt: the provider is busy or briefly broken, not refusing us.
_RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504}


async def _chat(messages: List[dict], max_tokens: int = 900,
                prefer: str = "", slot: str = "read") -> str:
    """Ask Qwen, dropping to a smaller model rather than giving up.

    Order: the model named by the caller, then whichever model answered this
    job last, then the primary, then each fallback. The first model is retried
    once after a short pause because a 429 is usually momentary. A 401 or 402
    means the key is wrong or out of credit, and no amount of retrying fixes
    that, so those stop immediately with the real message.

    Each attempt is capped at QWEN_ATTEMPT_TIMEOUT_S. The client-wide timeout
    is the budget for the whole request, so without a per-attempt cap one hung
    model can spend every second the check had.
    """
    global LAST_MODEL_USED
    import asyncio
    import httpx

    chain: List[str] = []
    for m in [prefer, _STICKY.get(slot), config.QWEN_MODEL,
              *config.QWEN_FALLBACKS]:
        if m and m not in chain:
            chain.append(m)
    attempts: List[str] = []

    async with httpx.AsyncClient(timeout=config.REQUEST_TIMEOUT_S) as client:
        for i, model in enumerate(chain):
            for attempt in (1, 2):          # one retry per model
                try:
                    r = await asyncio.wait_for(
                        client.post(
                            f"{config.OPENROUTER_BASE}/chat/completions",
                            headers=_headers(),
                            json={"model": model, "messages": messages,
                                  "max_tokens": max_tokens,
                                  "temperature": 0.1}),
                        timeout=config.QWEN_ATTEMPT_TIMEOUT_S)
                except asyncio.TimeoutError:
                    attempts.append(
                        f"{model}: no answer in "
                        f"{config.QWEN_ATTEMPT_TIMEOUT_S:.0f}s")
                    break
                except Exception as exc:    # noqa: BLE001 - network blip
                    attempts.append(f"{model}: {type(exc).__name__}")
                    break

                if r.status_code < 400:
                    LAST_MODEL_USED = model
                    _STICKY[slot] = model
                    data = r.json()
                    return data["choices"][0]["message"]["content"]

                attempts.append(f"{model}: {r.status_code}")

                if r.status_code in (401, 402, 403):
                    raise QwenUnavailable(
                        f"OpenRouter {r.status_code} - check OPENROUTER_API_KEY "
                        f"and your credit balance: {r.text[:200]}")

                if r.status_code in _RETRYABLE and attempt == 1 and i == 0:
                    await asyncio.sleep(config.QWEN_RETRY_SLEEP_S)
                    continue
                break                        # move to the next model

    raise QwenUnavailable("every Qwen model failed - " + "; ".join(attempts))


def crop_to_photo(image_bytes: bytes, box) -> bytes:
    """Cut a screenshot down to just the photograph inside it.

    Reverse image search matches on the whole picture. A forwarded screenshot
    is a photograph surrounded by headline text, app chrome and flat colour,
    and that surrounding material changes the composition enough that Google
    Lens can return nothing at all - which is exactly what happened on an NDTV
    screenshot where the headline filled almost half the frame. Searching the
    photograph on its own is the difference between five sources and zero.

    Qwen gives us the box; this only trusts it when it looks sane. A box that
    is tiny, inverted or covers nearly everything is more likely a hallucinated
    number than a real crop, and the cost of a bad crop is searching the wrong
    picture, so in that case we keep the original.

    Returns the original bytes unchanged whenever cropping is not clearly safe.
    """
    if not box or len(box) != 4:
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
        return image_bytes
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return image_bytes

    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return image_bytes

    w, h = x1 - x0, y1 - y0
    if w < 0.2 or h < 0.2:               # implausibly small
        return image_bytes
    if w * h > 0.90:                     # barely a crop; not worth the risk
        return image_bytes

    try:
        import io
        from PIL import Image

        im = Image.open(io.BytesIO(image_bytes))
        im.load()
        W, H = im.size
        px = (int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H))
        if px[2] - px[0] < 64 or px[3] - px[1] < 64:   # too small to search
            return image_bytes
        out = io.BytesIO()
        im.convert("RGB").crop(px).save(out, format="JPEG", quality=92)
        return out.getvalue()
    except Exception:                    # noqa: BLE001
        return image_bytes


def _data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"


def shrink_for_model(image_bytes: bytes, mime: str = "image/jpeg") -> tuple:
    """Send the model the smallest picture that still answers the question.

    Returns (bytes, mime). The ORIGINAL bytes are what we hash, search and
    crop - this smaller copy exists only for the duration of one API call, so
    nothing downstream sees a degraded image.

    Two changes: the long edge is capped at QWEN_MAX_IMAGE_PX, and the result
    is re-encoded as JPEG. A screenshot is mostly flat colour, so the PNG we
    receive is both large and lossless for no benefit to a model that is
    reading a headline.

    If Pillow is missing or the bytes are not a picture we can open, the
    original is returned unchanged. A slow check is better than no check.
    """
    try:
        import io

        from PIL import Image

        im = Image.open(io.BytesIO(image_bytes))
        im.load()
        w, h = im.size
        longest = max(w, h)
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        if longest > config.QWEN_MAX_IMAGE_PX:
            scale = config.QWEN_MAX_IMAGE_PX / float(longest)
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                           Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=config.QWEN_JPEG_QUALITY, optimize=False)
        out = buf.getvalue()
        if len(out) >= len(image_bytes) and longest <= config.QWEN_MAX_IMAGE_PX:
            return image_bytes, mime      # already small; do not grow it
        return out, "image/jpeg"
    except Exception:                      # noqa: BLE001
        return image_bytes, mime


READ_PROMPT = """You are looking at a screenshot of a social media post that someone \
has forwarded. Your job is only to READ it, not to judge whether it is true.

Return STRICT JSON with exactly these keys and nothing else:
{
  "photo_box":     "[x0, y0, x1, y1] of the MAIN PHOTOGRAPH only, as fractions of width and height between 0 and 1, excluding headline text, captions, app chrome, borders and whitespace. Use null if the whole image is already just the photograph.",
  "photo_kind":    "one of: person_portrait | event_scene | object_or_other. Use person_portrait when the photograph is mainly one or more people posed, speaking, or photographed head-and-shoulders - the kind of library picture a newspaper keeps on file and reuses for years. Use event_scene when it shows something happening: a flood, a crowd, a fire, a crash, damage, a protest.",
  "language_code": "one of: en-IN, hi-IN, mr-IN, ta-IN, bn-IN, te-IN, gu-IN, kn-IN, ml-IN, pa-IN",
  "language_name": "the language in English, e.g. Marathi",
  "claimed_event": "what the caption claims is happening, in English, one sentence",
  "claimed_place": "the place the caption claims, in English, or null",
  "claimed_time":  "the time the caption claims, e.g. 'yesterday', 'today', '2026', or null",
  "scene":         "what the PHOTOGRAPH itself shows, described plainly in at most 40 words, ignoring the caption. Mention visible signage, clothing, vehicles, weather, architecture, language on signboards, and anything that hints at country or season.",
  "notes":         "anything odd: watermarks, crop marks, a visible date, another outlet's logo",
  "caption_text":  "the text printed inside the image, exactly as written, in its own script. The headline and the first few lines are enough - stop at about 400 characters."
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
            {"type": "image_url",
             "image_url": {"url": _data_url(*shrink_for_model(image_bytes, mime))}},
        ],
    }], max_tokens=900)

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
        photo_kind=(d.get("photo_kind") or "").strip(),
        photo_box=d.get("photo_box") or None,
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
    content = await _chat([{"role": "user", "content": prompt}], max_tokens=500,
                          prefer=config.QWEN_JUDGE_MODEL, slot="judge")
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
