"""Shared data shapes. Keeping these in one file means the four of us can work
on different modules without breaking each other."""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field

Verdict = Literal["IN_CONTEXT", "OUT_OF_CONTEXT", "INSUFFICIENT_EVIDENCE"]


class ImageRead(BaseModel):
    """What Qwen2.5-VL got out of the picture. Qwen does the OCR itself, which is
    why there is no EasyOCR or Tesseract anywhere in this project."""
    caption_text: str = Field("", description="Words printed inside the image")
    language_code: str = Field("en-IN", description="BCP-47-ish, e.g. hi-IN")
    language_name: str = "English"
    scene: str = Field("", description="What the photograph actually shows")
    claimed_event: str = Field("", description="What the caption claims happened")
    claimed_place: Optional[str] = None
    claimed_time: Optional[str] = None
    notes: str = ""
    photo_kind: str = Field(
        "", description="person_portrait | event_scene | object_or_other")
    photo_box: Optional[List[float]] = Field(
        None, description="[x0,y0,x1,y1] of the photograph inside the screenshot, "
                          "as fractions of width/height")


class Evidence(BaseModel):
    title: str = ""
    url: str = ""
    domain: str = ""
    snippet: str = ""
    published: Optional[str] = None      # ISO date if we could find one
    thumbnail: Optional[str] = None
    credibility: float = 0.0
    similarity: float = 0.0              # MuRIL caption-vs-title similarity
    score: float = 0.0                   # combined ranking score

    # Does this page actually carry the SAME photograph, or merely a similar
    # one? Google Lens returns visual matches, which includes different photos
    # of the same subject - a different picture of the same politician, taken
    # months earlier, is not evidence that today's photo was recycled.
    page_image: Optional[str] = None     # the photo we found on that page
    phash_distance: Optional[int] = None # Hamming distance to the query photo
    same_photo: Optional[bool] = None    # None = could not check
    match_detail: str = ""               # e.g. "37 inliers", "3 raw matches"


class Result(BaseModel):
    verdict: Verdict
    confidence: float
    headline: str                        # one short line, English
    explanation_en: str
    explanation_local: str = ""
    language_code: str = "en-IN"
    language_name: str = "English"
    read: Optional[ImageRead] = None
    evidence: List[Evidence] = []
    earliest: Optional[Evidence] = None
    claim_evidence: List[Evidence] = []  # credible outlets reporting the CLAIM
    claim_note: str = ""                 # one line: is anyone reputable saying this?
    image_hash: str = ""                 # perceptual hash; key into the graph
    dataset_label: Optional[dict] = None # a human label, if this photo is in Fakeddit
    reused_count: int = 0                # from the Neo4j provenance graph
    timings_ms: dict = {}
    degraded: List[str] = []             # which parts ran in fallback mode
    source: str = "live"                 # "live" | "fixture"
