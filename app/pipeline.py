"""Orchestration: screenshot in, verdict + explanation out.

    1  READ     Qwen2.5-VL  - OCR, language, scene description
    2  SEARCH   SerpAPI     - where else this photo appears   \\  these two run
    3  SCORE    MuRIL       - caption vs evidence similarity   /  concurrently
    4  DECIDE   trained fusion head if present, else Qwen's own judgement,
                then a hard guard that can only make the answer MORE cautious
    5  EXPLAIN  template filled with retrieved facts, Sarvam translates it
    6  RECORD   Neo4j provenance graph

Two rules that are enforced in code, not just written in the report:

  * No fact in the explanation is generated. Every name, date and domain is
    copied from an evidence row. See build_explanation - it only ever
    interpolates, never asks a model to write a fact.
  * The guard in `apply_guard` can downgrade a confident answer to
    INSUFFICIENT_EVIDENCE, but can never upgrade one. The system is allowed to
    say "I don't know" over the model's objection; it is not allowed to say
    "definitely" over the guard's.
"""

import asyncio
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from . import config, evidence as ev, graph, textmodel, translate, vision
from .schemas import Evidence, ImageRead, Result

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "demo_cases.json"


# --------------------------------------------------------------- explanation
TEMPLATES = {
    "OUT_OF_CONTEXT": (
        "This photograph is real, but it does not belong to this story. "
        "It was already published by {domain} on {date}{about}. "
        "The caption here describes a different event."
    ),
    "IN_CONTEXT": (
        "This photograph does appear to belong to this story. "
        "The earliest report we found is from {domain} on {date}{about}, "
        "which matches what the caption says."
    ),
    "INSUFFICIENT_EVIDENCE": (
        "We could not check this one. We did not find enough reliable pages "
        "showing where this photograph first appeared, so we are not going to "
        "guess. Try a clearer screenshot, or check it by hand."
    ),
}

HEADLINES = {
    "OUT_OF_CONTEXT": "Wrong story",
    "IN_CONTEXT": "Matches",
    "INSUFFICIENT_EVIDENCE": "Not sure",
}


def build_explanation(verdict: str, earliest: Optional[Evidence]) -> str:
    """Fills a fixed sentence with retrieved facts. Nothing here is generated."""
    if verdict == "INSUFFICIENT_EVIDENCE" or earliest is None:
        return TEMPLATES["INSUFFICIENT_EVIDENCE"]
    about = f", in a report titled “{earliest.title.strip()}”" if earliest.title else ""
    try:
        date = datetime.strptime(earliest.published, "%Y-%m-%d").strftime("%d %B %Y")
    except (ValueError, TypeError):
        date = earliest.published or "an earlier date"
    return TEMPLATES[verdict].format(domain=earliest.domain or "another website",
                                     date=date, about=about)


# --------------------------------------------------------------- the guard
def apply_guard(verdict: str, confidence: float, items: List[Evidence],
                earliest: Optional[Evidence]) -> Tuple[str, float, List[str]]:
    """Can only make the answer more cautious. Never less."""
    notes: List[str] = []

    if not items:
        return "INSUFFICIENT_EVIDENCE", min(confidence, 0.4), \
               ["guard: no evidence at all"]

    if earliest is None and verdict != "INSUFFICIENT_EVIDENCE":
        notes.append("guard: no dated page from a source we trust")
        return "INSUFFICIENT_EVIDENCE", min(confidence, 0.5), notes

    best_cred = max((e.credibility for e in items), default=0.0)
    if best_cred < config.CREDIBILITY_FLOOR and verdict != "INSUFFICIENT_EVIDENCE":
        notes.append(f"guard: best source trust only {best_cred:.2f}")
        return "INSUFFICIENT_EVIDENCE", min(confidence, 0.5), notes

    if confidence < 0.35 and verdict != "INSUFFICIENT_EVIDENCE":
        notes.append("guard: model confidence below 0.35")
        return "INSUFFICIENT_EVIDENCE", confidence, notes

    return verdict, confidence, notes


# --------------------------------------------------------------- fixtures
def _load_fixtures() -> dict:
    try:
        return json.loads(FIXTURES.read_text())
    except Exception:                        # noqa: BLE001
        return {}


def fixture_for(image_hash: str) -> Optional[Result]:
    """The demo safety net. If this exact photo is one of our prepared demo
    cases, answer from the stored result. Set DEMO_MODE=false to force live."""
    if not config.DEMO_MODE:
        return None
    data = _load_fixtures().get(image_hash)
    if not data:
        return None
    try:
        r = Result(**data)
        r.source = "fixture"
        return r
    except Exception:                        # noqa: BLE001
        return None


# --------------------------------------------------------------- trained head
_head = None
_head_tried = False


def _load_head():
    """Use the trained fusion classifier if train/fusion_head.pt exists.
    Until you have trained one, Qwen's own judgement is used instead - and the
    response says which was used, so your results table can report both."""
    global _head, _head_tried
    if _head_tried:
        return _head
    _head_tried = True
    try:
        from train.fusion import load_head
        _head = load_head()
    except Exception:                        # noqa: BLE001
        _head = None
    return _head


# --------------------------------------------------------------- main entry
async def verify(image_bytes: bytes, mime: str, image_url: Optional[str],
                 force_live: bool = False) -> Result:
    t0 = time.perf_counter()
    timings: dict = {}
    degraded: List[str] = []
    image_hash = graph.phash(image_bytes)

    if not force_live:
        fx = fixture_for(image_hash)
        if fx is not None:
            fx.timings_ms = {"total": int((time.perf_counter() - t0) * 1000)}
            return fx

    # ---- step 1: read the screenshot
    t = time.perf_counter()
    try:
        read = await vision.read_image(image_bytes, mime)
    except vision.QwenUnavailable as exc:
        return Result(
            verdict="INSUFFICIENT_EVIDENCE", confidence=0.0,
            headline=HEADLINES["INSUFFICIENT_EVIDENCE"],
            explanation_en=TEMPLATES["INSUFFICIENT_EVIDENCE"],
            degraded=[f"qwen: {exc}"],
            timings_ms={"total": int((time.perf_counter() - t0) * 1000)},
        )
    timings["read_ms"] = int((time.perf_counter() - t) * 1000)

    # Say which model actually answered. If the primary was rate-limited and a
    # smaller one did the work, the report should not claim otherwise.
    if vision.LAST_MODEL_USED:
        degraded.append(f"model: {vision.LAST_MODEL_USED}")
        if vision.LAST_MODEL_USED != config.QWEN_MODEL:
            degraded.append(f"note: fell back from {config.QWEN_MODEL}")

    # second opinion on language, only when Qwen said plain English
    if read.language_code == "en-IN" and read.caption_text:
        lid = await translate.identify(read.caption_text)
        if lid and lid != "en-IN":
            read.language_code = lid

    # ---- step 2 + 3: evidence, then similarity
    t = time.perf_counter()
    items, notes = await ev.search(image_url, read.caption_text)
    degraded.extend(notes)
    timings["search_ms"] = int((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    if items:
        sims = textmodel.similarities(
            read.caption_text or read.claimed_event,
            [e.title or e.snippet for e in items],
        )
        for e, s in zip(items, sims):
            e.similarity = float(s)
        note = textmodel.status_note()
        if note:
            degraded.append(note)
    items = ev.rank(items)
    earliest = ev.earliest_credible(items)
    timings["score_ms"] = int((time.perf_counter() - t) * 1000)

    # ---- step 4: decide
    t = time.perf_counter()
    head = _load_head()
    decider = "qwen-zero-shot"
    if head is not None:
        try:
            verdict, confidence = head.predict(read, items, earliest)
            decider = "trained-fusion-head"
        except Exception:                    # noqa: BLE001
            head = None
    if head is None:
        j = await vision.judge(read, items)
        verdict, confidence = j["verdict"], j["confidence"]

    verdict, confidence, guard_notes = apply_guard(verdict, confidence, items, earliest)
    degraded.extend(guard_notes)
    timings["decide_ms"] = int((time.perf_counter() - t) * 1000)

    # ---- step 5: explain
    explanation_en = build_explanation(verdict, earliest)
    t = time.perf_counter()
    try:
        local, note = await translate.to_language(explanation_en, read.language_code)
        if note:
            degraded.append(note)
    except Exception as exc:                     # noqa: BLE001
        # Translation is presentation, not evidence. If Sarvam is down the user
        # still gets the verdict and the English explanation.
        local = explanation_en
        degraded.append(f"translate: failed ({type(exc).__name__}), English only")
    timings["translate_ms"] = int((time.perf_counter() - t) * 1000)

    # ---- step 6: record in the graph
    #
    # The graph is a record of what we decided, not an input to deciding it.
    # A database that is slow, unreachable or mid-restart must never be able to
    # take down a verdict we have already worked out - that would hand the whole
    # answer to the least important service in the pipeline.
    check_id = uuid.uuid4().hex
    reused = 0
    try:
        reused = graph.record(check_id, image_hash, read, items, verdict, confidence)
        gnote = graph.status_note()
        if gnote:
            degraded.append(gnote)
    except Exception as exc:                     # noqa: BLE001
        degraded.append(f"graph: write failed ({type(exc).__name__})")

    timings["total"] = int((time.perf_counter() - t0) * 1000)
    degraded.append(f"decider: {decider}")

    return Result(
        verdict=verdict,
        confidence=round(confidence, 3),
        headline=HEADLINES[verdict],
        explanation_en=explanation_en,
        explanation_local=local,
        language_code=read.language_code,
        language_name=read.language_name,
        read=read,
        evidence=items,
        earliest=earliest,
        reused_count=reused,
        timings_ms=timings,
        degraded=degraded,
        source="live",
    )
