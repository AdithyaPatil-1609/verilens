"""FastAPI entry point.

    GET  /                  the web page
    POST /api/verify        the one endpoint that matters
    GET  /api/health        which services are wired up
    GET  /api/reuse         photos reused across several different claims
    GET  /uploads/{name}    serves an uploaded image so the search API can see it
"""

import asyncio
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config, graph, pipeline
from .schemas import Result

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"
UPLOADS = ROOT / "uploads"
UPLOADS.mkdir(exist_ok=True)

MAX_BYTES = 12 * 1024 * 1024
ALLOWED = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}

app = FastAPI(title="VeriLens", version="0.1.0")


@app.exception_handler(Exception)
async def any_error(request: Request, exc: Exception):
    """Always answer in JSON.

    FastAPI's default 500 is the plain text "Internal Server Error", and the
    page does response.json() on it, so a backend bug surfaced to the user as
    `Unexpected token 'I'` - which says nothing about what actually broke. This
    returns the real exception type and message so the screen tells you where
    to look.
    """
    import traceback
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {exc}"[:400]},
    )


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
async def health():
    s = config.status()
    s["graph_note"] = graph.status_note()
    return s


@app.get("/api/dataset")
async def dataset():
    """Size and label split of the training corpus held in the graph."""
    if not config.ENABLE_GRAPH:
        return JSONResponse({"enabled": False})
    d = graph.dataset_stats()
    d["enabled"] = True
    return JSONResponse(d)


@app.get("/api/graph")
async def graph_for(phash: str):
    """The provenance subgraph around one photograph, for the UI to draw."""
    if not config.ENABLE_GRAPH:
        return JSONResponse({"enabled": False, "reason": "ENABLE_GRAPH is false"})
    data = graph.graph_view(phash)
    if not data:
        return JSONResponse({"enabled": True, "found": False})
    data["enabled"] = True
    data["found"] = True
    return JSONResponse(data)


@app.get("/api/reuse")
async def reuse():
    """Photos that have been attached to more than one distinct claim.
    This is the Neo4j demo moment - show it after two or three checks."""
    return {"photos": graph.reuse_report()}


@app.get("/uploads/{name}")
async def serve_upload(name: str):
    p = (UPLOADS / name).resolve()
    if not str(p).startswith(str(UPLOADS.resolve())) or not p.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(p)


@app.post("/api/verify", response_model=Result)
async def verify(request: Request,
                 file: UploadFile = File(...),
                 force_live: str = Form("false")):
    if file.content_type not in ALLOWED:
        raise HTTPException(415, f"Send a JPEG, PNG or WebP. Got {file.content_type}.")

    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 12 MB.")

    # The reverse image search needs a URL it can fetch, so the upload is saved
    # and served. PUBLIC_BASE_URL must be your ngrok/tunnel address when running
    # locally, otherwise SerpAPI cannot reach localhost.
    name = f"{uuid.uuid4().hex}{ALLOWED[file.content_type]}"
    (UPLOADS / name).write_bytes(data)
    import os
    base = config.PUBLIC_BASE_URL or str(request.base_url).rstrip("/")
    image_url = f"{base}/uploads/{name}" if not base.startswith("http://localhost") else None

    try:
        result = await asyncio.wait_for(
            pipeline.verify(data, file.content_type, image_url,
                            force_live=force_live.lower() == "true"),
            timeout=config.HARD_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        return JSONResponse(status_code=200, content=Result(
            verdict="INSUFFICIENT_EVIDENCE", confidence=0.0,
            headline="Not sure",
            explanation_en=("This check took too long, so we stopped it rather than "
                            "keep you waiting. Please try again."),
            degraded=[f"timeout after {config.HARD_TIMEOUT_S}s"],
        ).model_dump())

    return result


app.mount("/static", StaticFiles(directory=STATIC), name="static")
