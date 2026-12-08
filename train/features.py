"""Feature extraction for the trainable fusion head.

Deliberately COMPACT. With roughly a thousand labelled samples, feeding two
768-dimensional MuRIL vectors straight into a classifier would overfit in about
four epochs and the number you reported would be meaningless. So the embeddings
are collapsed into a handful of similarity measurements, and the rest of the
features describe the evidence rather than the text.

Twelve features, all of them explainable to an examiner in one sentence each -
which matters, because you will be asked.
"""

from datetime import datetime
from typing import List, Optional

from app.schemas import Evidence, ImageRead

FEATURE_NAMES = [
    "cos_caption_scene",     # does the caption agree with what the photo shows?
    "sim_max",               # best caption-to-evidence-title match
    "sim_mean",              # average match across the evidence we kept
    "sim_spread",            # max - min: is one page a much better match?
    "cred_max",              # most trustworthy site we found
    "cred_earliest",         # how much we trust the oldest page
    "n_evidence",            # how many pages came back (scaled)
    "n_credible",            # how many we actually trust (scaled)
    "has_dated_credible",    # 1 if we found a dated page from a trusted site
    "age_years",             # how old the earliest credible page is
    "claim_is_recent",       # does the caption claim 'today' / 'yesterday'?
    "age_vs_claim_gap",      # the big one: old photo + recent claim = suspicious
]
N_FEATURES = len(FEATURE_NAMES)

_RECENT_WORDS = {
    "today", "yesterday", "now", "just now", "this morning", "tonight",
    "breaking", "currently", "this week", "last night", "आज", "कल", "अभी",
    "இன்று", "আজ", "आत्ताच", "ताजा",
}


def _years_since(iso: Optional[str]) -> float:
    if not iso:
        return 0.0
    try:
        d = datetime.strptime(iso, "%Y-%m-%d")
    except (ValueError, TypeError):
        return 0.0
    return max(0.0, (datetime.now() - d).days / 365.25)


def _claim_recent(read: ImageRead) -> float:
    blob = " ".join(filter(None, [read.claimed_time, read.caption_text])).lower()
    return 1.0 if any(w in blob for w in _RECENT_WORDS) else 0.0


def extract(read: ImageRead, items: List[Evidence],
            earliest: Optional[Evidence],
            cos_caption_scene: float = 0.0) -> List[float]:
    """One row of features. Order must match FEATURE_NAMES."""
    sims = [e.similarity for e in items] or [0.0]
    creds = [e.credibility for e in items] or [0.0]
    n_cred = sum(1 for e in items if e.credibility >= 0.5)

    age = _years_since(earliest.published if earliest else None)
    recent = _claim_recent(read)

    return [
        float(cos_caption_scene),
        float(max(sims)),
        float(sum(sims) / len(sims)),
        float(max(sims) - min(sims)),
        float(max(creds)),
        float(earliest.credibility if earliest else 0.0),
        min(len(items) / 10.0, 1.0),
        min(n_cred / 5.0, 1.0),
        1.0 if earliest else 0.0,
        min(age / 10.0, 1.0),
        recent,
        # an old photo presented as happening today is the core signal
        min(age / 10.0, 1.0) * recent,
    ]
