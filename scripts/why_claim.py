"""Why did the claim search find nothing it trusts, and why was the crop skipped?

    python3 -m scripts.why_claim demo/test_images/test_bengali_assembly.png

Prints every page the claim search saw, with the credibility we assign its
domain, so a gap in the trusted-source list is visible as a list of real
domains rather than guessed at. Then prints the photo box the model returned
and what crop_to_photo did with it.
"""
from __future__ import annotations

import asyncio
import mimetypes
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, evidence as ev, vision        # noqa: E402


async def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    src = Path(sys.argv[1])
    if not src.is_absolute():
        src = ROOT / src
    data = src.read_bytes()
    mime = mimetypes.guess_type(src.name)[0] or "image/png"

    print("reading the image ...")
    read = await vision.read_image(data, mime)
    print(f"  language    {read.language_code}")
    print(f"  photo_kind  {read.photo_kind!r}")
    print(f"  photo_box   {read.photo_box!r}")
    print(f"  claimed     {read.claimed_event[:150]}")
    print(f"  caption     {read.caption_text[:120]}")
    print()

    # ---- what the crop did
    out = vision.crop_to_photo(data, read.photo_box)
    if out is data:
        print("CROP: skipped - crop_to_photo rejected the box")
        if read.photo_box and len(read.photo_box) == 4:
            x0, y0, x1, y1 = (float(v) for v in read.photo_box)
            w, h = x1 - x0, y1 - y0
            print(f"  width {w:.2f}  height {h:.2f}  area {w*h:.2f}")
            if w < 0.2 or h < 0.2:
                print("  reason: box is thinner than 20% of the frame")
            elif w * h > 0.90:
                print("  reason: box covers more than 90% of the frame")
            else:
                print("  reason: cropped pixels came out under 64px, or box invalid")
    else:
        print(f"CROP: ok - {len(out)//1024} KB cropped from {len(data)//1024} KB")
    print()

    # ---- what the claim search actually saw
    queries = []
    q = " ".join(x for x in (read.claimed_event, read.claimed_place or "") if x).strip()
    if len(q) >= 12:
        queries.append(q[:300])
    if len(read.caption_text.strip()) >= 12:
        queries.append(read.caption_text.strip()[:200])

    for i, query in enumerate(queries, 1):
        print(f"QUERY {i}: {query[:160]}")
        try:
            items = await ev._serpapi_web(query)
        except Exception as exc:                      # noqa: BLE001
            print(f"  failed: {type(exc).__name__}: {exc}")
            continue
        print(f"  {len(items)} results")
        for e in items:
            mark = "TRUSTED" if e.credibility >= config.CREDIBILITY_FLOOR else "   -   "
            print(f"    {mark} {e.credibility:.2f}  {e.domain:<34} {(e.title or '')[:60]}")
        print()

    print(f"credibility floor is {config.CREDIBILITY_FLOOR}")
    print(f"default for an unknown domain is {config.DEFAULT_CREDIBILITY}")


if __name__ == "__main__":
    asyncio.run(main())
