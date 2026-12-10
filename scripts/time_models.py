"""Time every model in the chain on the REAL screenshot, and say which to use.

    python3 -m scripts.time_models demo/test_images/test_bengali_assembly.png

The reading step costs 32 seconds and we do not know how that splits between
a dead primary model and a slow big one. Guessing wastes a demo slot, so this
sends the same READ_PROMPT and the same image to each model in turn and
reports status, wall time, and whether the JSON came back usable.

The fastest model that returns a complete, correct read is the one to put
first. "Correct" is not negotiable for speed: a model that answers in 3
seconds and misses the Bengali caption is worse than one that takes 12.
"""
from __future__ import annotations

import asyncio
import json
import mimetypes
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx                                  # noqa: E402

from app import config, vision                # noqa: E402

CANDIDATES = [config.QWEN_MODEL] + [m for m in config.QWEN_FALLBACKS
                                    if m != config.QWEN_MODEL]


async def try_model(client: httpx.AsyncClient, model: str,
                    messages: list) -> tuple:
    t = time.perf_counter()
    try:
        r = await client.post(
            f"{config.OPENROUTER_BASE}/chat/completions",
            headers={"Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
                     "Content-Type": "application/json"},
            json={"model": model, "messages": messages,
                  "max_tokens": 800, "temperature": 0.1},
        )
    except Exception as exc:                  # noqa: BLE001
        return time.perf_counter() - t, "ERR", type(exc).__name__, {}
    dt = time.perf_counter() - t
    if r.status_code >= 400:
        return dt, str(r.status_code), r.text[:90].replace("\n", " "), {}
    try:
        content = r.json()["choices"][0]["message"]["content"]
        data = vision._parse_json(content)
    except Exception as exc:                  # noqa: BLE001
        return dt, "BADJSON", type(exc).__name__, {}
    return dt, "ok", "", data


async def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    src = Path(sys.argv[1])
    if not src.is_absolute():
        src = ROOT / src
    data = src.read_bytes()
    mime = mimetypes.guess_type(src.name)[0] or "image/png"

    small, smime = vision.shrink_for_model(data, mime)
    messages = [{"role": "user", "content": [
        {"type": "text", "text": vision.READ_PROMPT},
        {"type": "image_url",
         "image_url": {"url": vision._data_url(small, smime)}},
    ]}]

    print(f"image {src.name}  ({len(data)//1024} KB on disk, "
          f"{len(small)//1024} KB sent as {smime})\n")
    print(f"{'model':<40}{'time':>8}  {'status':<9}detail")
    print("-" * 96)

    results = []
    async with httpx.AsyncClient(timeout=90.0) as client:
        for m in CANDIDATES:
            dt, status, detail, parsed = await try_model(client, m, messages)
            lang = parsed.get("language_code", "")
            cap = (parsed.get("caption_text") or "")[:40].replace("\n", " ")
            box = "box" if parsed.get("photo_box") else "NO BOX"
            extra = detail or f"{lang} {box} | {cap}"
            print(f"{m:<40}{dt:>7.1f}s  {status:<9}{extra}")
            results.append((dt, status, m, parsed))
            await asyncio.sleep(2)   # do not rate-limit ourselves

    good = [r for r in results if r[1] == "ok"
            and r[3].get("caption_text") and r[3].get("photo_box")]
    print()
    if not good:
        print("No model returned a complete read. Keep the chain as it is.")
        return
    good.sort()
    dt, _, best, parsed = good[0]
    print(f"FASTEST COMPLETE READ: {best}  ({dt:.1f}s)")
    print(f"  language   {parsed.get('language_code')}")
    print(f"  caption    {(parsed.get('caption_text') or '')[:160]}")
    print(f"  event      {parsed.get('claimed_event')}")
    print(f"  photo_kind {parsed.get('photo_kind')}")
    print()
    print("To use it, put this line in .env.local and restart the server:")
    print(f"  QWEN_MODEL={best}")
    print()
    print("Full ranking of the models that answered completely:")
    for dt, _, m, _p in good:
        print(f"  {dt:>6.1f}s  {m}")


if __name__ == "__main__":
    asyncio.run(main())
