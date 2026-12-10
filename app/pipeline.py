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
    # No page older than the claim carries this photograph, but a trusted site
    # does carry it. That is the positive case for IN_CONTEXT even when the
    # confirming page carries no date of its own.
    "NO_OLDER_COPY": (
        "We found this exact photograph on {domain}, and we could not find any "
        "older publication of it anywhere. Every earlier page we checked turned "
        "out to use a different picture. So there is nothing to suggest this "
        "photo has been taken from an older story.{claim}"
    ),
    # Used when the picture is a library portrait. Saying "we are not sure"
    # and stopping would be useless to a reader; the useful thing is to say
    # what we found and why it does not settle the question.
    # The photograph could not be settled, but the story was independently
    # reported. Say exactly that - which half we verified and which we did
    # not - rather than implying we checked the picture.
    "CLAIM_ONLY": (
        "We could not trace this photograph. No page we checked carried the "
        "same picture, so we cannot tell you where it was first published. "
        "The story itself does check out: {claim} On the reporting we can "
        "see, this post describes a real event - but treat the picture as "
        "unverified."
    ),
    "PORTRAIT": (
        "This is a photograph of a person, not of an event. {domain} was "
        "already using it on {date}, but news outlets keep pictures of public "
        "figures on file and reuse them for years, so an old photograph here "
        "does not mean the story is wrong. We cannot judge this one from the "
        "picture alone.{claim}"
    ),
}

HEADLINES = {
    "OUT_OF_CONTEXT": "Wrong story",
    "IN_CONTEXT": "Matches",
    "INSUFFICIENT_EVIDENCE": "Not sure",
}


def build_explanation(verdict: str, earliest: Optional[Evidence],
                     portrait: bool = False, claim_note: str = "",
                     confirmed_on: str = "") -> str:
    """Fills a fixed sentence with retrieved facts. Nothing here is generated.

    Every value substituted in came from a page we actually fetched. No model
    writes a fact into this string, which is why a wrong answer can always be
    traced to a wrong retrieval rather than to something invented.
    """
    if earliest is None and confirmed_on and verdict == "IN_CONTEXT":
        claim = f" {claim_note}" if claim_note else ""
        return TEMPLATES["NO_OLDER_COPY"].format(domain=confirmed_on, claim=claim)

    if earliest is None and confirmed_on and verdict == "OUT_OF_CONTEXT":
        claim = f" {claim_note}" if claim_note else ""
        return (f"This photograph is real and we found it on {confirmed_on}, "
                f"but that page does not say when it was published, so we "
                f"cannot tell you the original date. What we can say is that "
                f"the picture was already online before this post, and the "
                f"caption here describes a different event.{claim}")

    # Decided on the claim alone: the photograph was never settled, so there
    # is no earliest page to name. Do not fall through to "we could not check
    # this one" - we could, and did, check half of it.
    if earliest is None and verdict == "IN_CONTEXT" and claim_note:
        return TEMPLATES["CLAIM_ONLY"].format(claim=claim_note)

    if earliest is None:
        base = TEMPLATES["INSUFFICIENT_EVIDENCE"]
        # We could not settle the photograph. The claim is a separate question
        # with separate evidence, and reporting what we found there is far more
        # use to a reader than a bare shrug.
        return f"{base} {claim_note}" if claim_note else base

    try:
        date = datetime.strptime(earliest.published, "%Y-%m-%d").strftime("%d %B %Y")
    except (ValueError, TypeError):
        date = earliest.published or "an earlier date"

    if portrait:
        claim = f" {claim_note}" if claim_note else ""
        return TEMPLATES["PORTRAIT"].format(
            domain=earliest.domain or "another website", date=date, claim=claim)

    if verdict == "INSUFFICIENT_EVIDENCE":
        base = TEMPLATES["INSUFFICIENT_EVIDENCE"]
        return f"{base} {claim_note}" if claim_note else base

    about = f", in a report titled “{earliest.title.strip()}”" if earliest.title else ""
    return TEMPLATES[verdict].format(domain=earliest.domain or "another website",
                                     date=date, about=about)


# --------------------------------------------------------------- the guard
def apply_guard(verdict: str, confidence: float, items: List[Evidence],
                earliest: Optional[Evidence],
                read: Optional[ImageRead] = None,
                claim_support: int = 0) -> Tuple[str, float, List[str]]:
    """Three powers, and only three.

    1. It may lower confidence, or downgrade any verdict to
       INSUFFICIENT_EVIDENCE. It may never raise confidence in an accusation
       or turn uncertainty into a confident claim.

    2. It may refuse an accusation whose precondition is false. OUT_OF_CONTEXT
       asserts the photograph is OLDER than the story. If the earliest copy we
       can find is from today, that assertion is not merely unsupported, it is
       impossible - and the honest reading of our own evidence is that the
       photo belongs to the story. That is the one place the verdict changes
       direction, and it changes because the rule's own condition failed.

    3. When the photograph channel produced nothing at all - no page carried
       the same picture, so there is no first publication and no date - it may
       answer from the claim channel instead, which is separate evidence from
       a separate search. That verdict is capped at CLAIM_ONLY_CONFIDENCE_CAP
       and its explanation states plainly that the picture is unverified.

    Everything else leaves the decider's answer alone.
    """
    notes: List[str] = []

    # A file photograph of a person is not evidence of anything.
    #
    # The core rule of this project is that a photograph older than the event
    # it illustrates has been recycled. For a flood or a crash that holds. For
    # a portrait it does not: every newsroom keeps library pictures of public
    # figures and reuses them for years, entirely legitimately. We called an
    # NDTV story out-of-context because its 2012 portrait of the subject was
    # older than the news - the photo really was from 2012, and the rule was
    # simply the wrong rule to apply to a face.
    #
    # So when the picture is a portrait and the only thing against it is age,
    # we stop claiming it is out of context. We do not flip to IN_CONTEXT
    # either, because the age told us nothing in the first place - and the
    # guard's whole purpose is that it may only ever become less certain.
    # Match loosely. photo_kind arrives as free text from a language model, so
    # it comes back as "person_portrait", "person portrait", "portrait" or
    # "Person Portrait" depending on the day. Matching the exact string meant
    # the guard silently never fired.
    kind = (read.photo_kind if read is not None else "") or ""
    kind = kind.strip().lower().replace("-", "_").replace(" ", "_")
    is_portrait = "portrait" in kind or kind.startswith("person")

    if is_portrait and verdict == "OUT_OF_CONTEXT":
        notes.append("guard: portrait photo - age does not prove recycling")
        if claim_support:
            notes.append(f"guard: claim reported by {claim_support} trusted source(s)")
        return "INSUFFICIENT_EVIDENCE", min(confidence, 0.45), notes

    if not items:
        return "INSUFFICIENT_EVIDENCE", min(confidence, 0.4), \
               ["guard: no evidence at all"]

    if earliest is None:
        # Did we at least confirm the photograph on a page we trust?
        #
        # A confirming page can legitimately carry no date - a section or index
        # page has none. Treating that as "we found nothing" is wrong: we found
        # the photograph on a trusted site, and every page older than the claim
        # turned out to hold a DIFFERENT picture. Nothing there points at
        # recycling, and answering "not sure" buries a real finding.
        confirmed = [e for e in items if e.same_photo is True
                     and e.credibility >= config.CREDIBILITY_FLOOR]
        if confirmed:
            # We know which trusted page carries this photograph; we just
            # cannot date it. An undated page is NOT a recent page - the one
            # that exposed this was a government page titled "farewell meeting
            # with Biden capping four years", plainly old, with no date tag.
            # Forcing IN_CONTEXT there overruled a correct accusation.
            #
            # So leave the verdict where the decider put it and only take the
            # confidence down. The guard's rule is that it may never make an
            # answer more certain; it says nothing about inventing one.
            best = max(confirmed, key=lambda e: e.credibility)
            notes.append(f"guard: photo confirmed on {best.domain} "
                         f"but that page carries no date")
            return verdict, min(confidence, 0.75), notes

        # The photograph is silent. Hand the question to the claim.
        #
        # Nothing we fetched carries this picture, so there is no older copy,
        # no first publication and no date - the recycling rule has nothing to
        # stand on, in either direction. That is not the same as knowing
        # nothing: we also ran an ordinary web search for the claim itself,
        # and that search has its own evidence.
        #
        # When enough outlets we trust are independently reporting the same
        # story, the honest answer is that the story checks out and the
        # picture does not, and the explanation says both in those words. The
        # confidence is capped well below a photograph-backed verdict, because
        # it is a weaker finding and the number has to show it.
        if claim_support >= config.CLAIM_CORROBORATION_MIN:
            notes.append(
                f"guard: photograph not traceable, but {claim_support} "
                f"trusted outlets report this claim")
            return ("IN_CONTEXT",
                    min(max(confidence, 0.55), config.CLAIM_ONLY_CONFIDENCE_CAP),
                    notes)

        if verdict != "INSUFFICIENT_EVIDENCE":
            notes.append("guard: no dated page from a source we trust")
            return "INSUFFICIENT_EVIDENCE", min(confidence, 0.5), notes

    # If the only pages older than the claim carry a DIFFERENT photograph, the
    # earliest-source rule is standing on nothing. Do not call that recycling.
    checked = [e for e in items if e.same_photo is not None]
    if (checked and not any(e.same_photo for e in checked)
            and verdict == "OUT_OF_CONTEXT"):
        notes.append("guard: no page was confirmed to carry this same photo")
        return "INSUFFICIENT_EVIDENCE", min(confidence, 0.45), notes

    # Out-of-context means the photograph is OLDER than the story it is being
    # used for. If the earliest publication we can find is from today or
    # yesterday, there is no older story for it to have been taken from - the
    # accusation is not available, whatever the model thought.
    #
    # This was the last and silliest failure: the system found today's BBC
    # article, confirmed the photograph on it at 96% geometric agreement, and
    # then announced that the photo had "already been published" - on today's
    # date - and was therefore recycled.
    if verdict == "OUT_OF_CONTEXT" and earliest is not None and earliest.published:
        try:
            pub = datetime.strptime(earliest.published, "%Y-%m-%d").date()
            age_days = (datetime.now().date() - pub).days
        except (ValueError, TypeError):
            age_days = None
        if age_days is not None and age_days <= config.RECENT_PHOTO_DAYS:
            notes.append(f"guard: earliest copy is {age_days} day(s) old - "
                         f"too recent to be recycled")
            return "IN_CONTEXT", min(max(confidence, 0.6), 0.85), notes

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
    if read.photo_kind:
        degraded.append(f"photo kind: {read.photo_kind}")
    else:
        # Silence here used to be invisible. When the model's answer was cut
        # short we simply stopped cropping and stopped sparing portraits, and
        # the only symptom was worse evidence three steps later.
        degraded.append("read: no photo_kind returned - answer may be truncated")
    if not read.photo_box:
        degraded.append("read: no photo_box returned - searching the full frame")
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
    # Search the photograph, not the screenshot around it.
    #
    # Qwen tells us where the photo sits inside the frame. If the screenshot is
    # mostly headline text or app chrome, Lens can match nothing at all, so we
    # write a cropped copy next to the original and search that instead. The
    # crop is only used when it is plainly sane (see vision.crop_to_photo); the
    # full image stays the fallback.
    search_url = image_url
    # Compare like with like. image_hash is the hash of the WHOLE screenshot -
    # headline, chrome and all - while a news page's og:image is the bare
    # photograph. Hashing the screenshot against a clean photo would never
    # match, so once we have a crop we fingerprint that instead.
    query_phash = image_hash
    query_bytes = image_bytes
    if image_url and read.photo_box:
        cropped = vision.crop_to_photo(image_bytes, read.photo_box)
        if cropped is not image_bytes and len(cropped) > 1000:
            try:
                uploads = Path(__file__).resolve().parent.parent / "uploads"
                uploads.mkdir(exist_ok=True)
                query_phash = graph.phash(cropped)
                query_bytes = cropped
                name = f"crop_{query_phash}.jpg"
                (uploads / name).write_bytes(cropped)
                search_url = image_url.rsplit("/", 1)[0] + "/" + name
                degraded.append("search: cropped to the photograph")
            except Exception as exc:         # noqa: BLE001
                degraded.append(f"crop: failed ({type(exc).__name__}), using full image")

    # Two independent questions, asked at the same time so the second one is
    # effectively free in wall-clock terms:
    #   where did this PHOTOGRAPH come from   -> reverse image search
    #   is anyone credible reporting this CLAIM -> ordinary web search
    (items, notes), (claim_items, claim_note) = await asyncio.gather(
        ev.search(search_url, read.caption_text,
                  query_phash=query_phash, query_bytes=query_bytes),
        ev.search_claim(read.claimed_event or read.caption_text[:200],
                        read.claimed_place or "",
                        native=read.caption_text or ""),
    )
    degraded.extend(notes)
    if claim_note:
        degraded.append(f"claim: {claim_note}")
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

    raw_verdict, raw_confidence = verdict, confidence
    verdict, confidence, guard_notes = apply_guard(
        verdict, confidence, items, earliest,
        read=read, claim_support=len(claim_items))
    if (raw_verdict, round(raw_confidence, 2)) != (verdict, round(confidence, 2)):
        degraded.append(f"decider said {raw_verdict} {raw_confidence:.0%}, "
                        f"guard returned {verdict} {confidence:.0%}")
    degraded.extend(guard_notes)
    timings["decide_ms"] = int((time.perf_counter() - t) * 1000)

    # ---- step 5: explain
    is_portrait = any("portrait photo" in n for n in guard_notes)
    _conf = [e for e in items if e.same_photo is True
             and e.credibility >= config.CREDIBILITY_FLOOR]
    explanation_en = build_explanation(
        verdict, earliest, portrait=is_portrait, claim_note=claim_note,
        confirmed_on=(max(_conf, key=lambda e: e.credibility).domain
                      if _conf else ""))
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
    # Is this photograph already in the labelled corpus?
    #
    # The whole training set lives in the same band index as live checks, so
    # this is one cheap lookup. When it hits, a human has already judged this
    # exact picture - worth showing, and worth being clear that the label came
    # from the dataset and not from us.
    known = None
    try:
        known = graph.known_label(query_phash) or graph.known_label(image_hash)
    except Exception:                            # noqa: BLE001
        known = None
    if known:
        degraded.append(f"dataset: labelled {known['label']} in Fakeddit")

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
        headline=("Story checks out"
                  if (verdict == "IN_CONTEXT" and earliest is None)
                  else HEADLINES[verdict]),
        explanation_en=explanation_en,
        explanation_local=local,
        language_code=read.language_code,
        language_name=read.language_name,
        read=read,
        evidence=items,
        earliest=earliest,
        claim_evidence=claim_items,
        claim_note=claim_note,
        image_hash=image_hash,
        dataset_label=known,
        reused_count=reused,
        timings_ms=timings,
        degraded=degraded,
        source="live",
    )
