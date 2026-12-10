"""Run one image through the real pipeline with NO timeout, and print where
the seconds actually go.

    python3 -m scripts.time_pipeline demo/test_images/test_bengali_assembly.png

This is the same code path as POST /api/verify - same upload file, same
public URL, same pipeline.verify - with asyncio.wait_for removed, so a slow
check finishes instead of being cut off. Every stage is timed twice: by the
pipeline itself (timings_ms) and by this script's own wall clock, so a stage
that hangs is visible even if the pipeline never records it.
"""
from __future__ import annotations

import asyncio
import mimetypes
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, graph, pipeline        # noqa: E402

UPLOADS = ROOT / "uploads"


async def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    src = Path(sys.argv[1])
    if not src.is_absolute():
        src = ROOT / src
    if not src.is_file():
        print(f"no such image: {src}")
        return

    data = src.read_bytes()
    mime = mimetypes.guess_type(src.name)[0] or "image/png"
    name = f"{uuid.uuid4().hex}{src.suffix}"
    (UPLOADS).mkdir(exist_ok=True)
    (UPLOADS / name).write_bytes(data)

    base = config.PUBLIC_BASE_URL or ""
    image_url = f"{base}/uploads/{name}" if base.startswith("https://") else None

    print(f"image      {src.name}  ({len(data)//1024} KB, {mime})")
    print(f"public URL {image_url or 'NONE - SerpAPI cannot reach the image'}")
    print(f"hard timeout in the app is {config.HARD_TIMEOUT_S}s "
          f"(ignored here so we can see the real cost)")
    print()

    # time the two graph lookups on their own first
    t = time.perf_counter()
    h = graph.phash(data)
    print(f"  phash                 {int((time.perf_counter()-t)*1000):>6} ms   {h}")
    t = time.perf_counter()
    lab = graph.known_label(h)
    print(f"  known_label           {int((time.perf_counter()-t)*1000):>6} ms   {lab}")
    print()

    print("running the full pipeline ...")
    t0 = time.perf_counter()
    res = await pipeline.verify(data, mime, image_url, force_live=True)
    wall = time.perf_counter() - t0

    print()
    print(f"WALL CLOCK            {wall:6.1f} s")
    print()
    print("stage timings reported by the pipeline:")
    for k, v in (res.timings_ms or {}).items():
        print(f"  {k:<20} {v/1000:6.1f} s")
    accounted = sum(v for k, v in (res.timings_ms or {}).items() if k != "total")
    print(f"  {'(unaccounted)':<20} "
          f"{(res.timings_ms.get('total', 0) - accounted)/1000:6.1f} s")
    print()
    print(f"verdict     {res.verdict}  {res.confidence:.0%}")
    print(f"headline    {res.headline}")
    print(f"language    {getattr(res, 'language_code', '?')}")
    print(f"evidence    {len(res.evidence or [])} pages, "
          f"{len(res.claim_evidence or [])} claim pages")
    print(f"dataset     {res.dataset_label}")
    print("notes:")
    for d in res.degraded or []:
        print(f"  - {d}")
    print()
    print("explanation (English):")
    print(" ", (res.explanation_en or "")[:400])
    if getattr(res, "explanation_local", None):
        print("explanation (local language):")
        print(" ", res.explanation_local[:400])


if __name__ == "__main__":
    asyncio.run(main())
