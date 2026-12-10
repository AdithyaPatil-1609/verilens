"""Make the reading step affordable: send a smaller image, ask for a shorter
answer, and stop cutting off models that were about to succeed.

Run from the repo root:  python3 scripts/patch_fast.py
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


# ----------------------------------------------------------------- config.py
# 18s was measured as too tight: the 235B needs 52s on a dense Bengali card and
# was being killed at 18, which then burned the rest of the chain for nothing.
edit("app/config.py",
     'QWEN_ATTEMPT_TIMEOUT_S = float(os.getenv("QWEN_ATTEMPT_TIMEOUT_S", "18"))',
     'QWEN_ATTEMPT_TIMEOUT_S = float(os.getenv("QWEN_ATTEMPT_TIMEOUT_S", "40"))',
     "config: attempt cap 18s -> 40s")

edit("app/config.py",
     'QWEN_JUDGE_MODEL = os.getenv("QWEN_JUDGE_MODEL",\n'
     '                             "qwen/qwen3-vl-30b-a3b-instruct")',
     '''QWEN_JUDGE_MODEL = os.getenv("QWEN_JUDGE_MODEL",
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
QWEN_JPEG_QUALITY = int(os.getenv("QWEN_JPEG_QUALITY", "85"))''',
     "config: image budget for the vision model")

# ----------------------------------------------------------------- vision.py
edit("app/vision.py",
     '''def _data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"''',
     '''def _data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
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
        return image_bytes, mime''',
     "vision: shrink_for_model")

edit("app/vision.py",
     '''            {"type": "image_url", "image_url": {"url": _data_url(image_bytes, mime)}},
        ],
    }], max_tokens=800)''',
     '''            {"type": "image_url",
             "image_url": {"url": _data_url(*shrink_for_model(image_bytes, mime))}},
        ],
    }], max_tokens=600)''',
     "vision: read_image sends the shrunk copy")

# The answer is generated token by token, and Indian-language script is
# expensive in tokens. An unbounded "every word" transcription of a Bengali
# news card is most of the generation time, and nothing downstream uses more
# than the first few hundred characters.
edit("app/vision.py",
     '''  "caption_text":  "every word of text printed inside the image, exactly as written, in its own script",''',
     '''  "caption_text":  "the text printed inside the image, exactly as written, in its own script. The headline and the first few lines are enough - stop at about 400 characters.",''',
     "vision: bound the transcription")

edit("app/vision.py",
     '''  "scene":         "what the PHOTOGRAPH itself shows, described plainly, ignoring the caption. Mention visible signage, clothing, vehicles, weather, architecture, language on signboards, and anything that hints at country or season.",''',
     '''  "scene":         "what the PHOTOGRAPH itself shows, described plainly in at most 40 words, ignoring the caption. Mention visible signage, clothing, vehicles, weather, architecture, language on signboards, and anything that hints at country or season.",''',
     "vision: bound the scene description")

edit("app/vision.py",
     '''  "claimed_event": "what the caption claims is happening, in English, one sentence",''',
     '''  "claimed_event": "what the caption claims is happening, in English, one sentence of at most 30 words",''',
     "vision: bound the claimed event")

print("done")
