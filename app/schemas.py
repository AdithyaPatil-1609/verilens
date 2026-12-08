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
    reused_count: int = 0                # from the Neo4j provenance graph
    timings_ms: dict = {}
    degraded: List[str] = []             # which parts ran in fallback mode
    source: str = "live"                 # "live" | "fixture"
