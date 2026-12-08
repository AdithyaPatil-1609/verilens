"""MuRIL - Google's encoder pretrained on 17 Indian languages and on
transliterated (Hinglish-style) text.

Its job here is small and honest: measure how close the caption is in meaning to
each evidence page title. That similarity feeds the ranking in evidence.rank.

MuRIL is loaded lazily on first use, so the server starts instantly and you only
pay the download cost once. If torch/transformers are not installed, or the
download fails, we fall back to a word-overlap score and record that the run was
degraded - the pipeline keeps working either way.
"""

import re
import threading
from typing import List, Optional

from . import config

_lock = threading.Lock()
_tokenizer = None
_model = None
_torch = None
_load_failed: Optional[str] = None


def _load() -> bool:
    global _tokenizer, _model, _torch, _load_failed
    if _model is not None:
        return True
    if _load_failed or not config.ENABLE_MURIL:
        return False
    with _lock:
        if _model is not None:
            return True
        try:
            import torch
            from transformers import AutoTokenizer, AutoModel
            _torch = torch
            _tokenizer = AutoTokenizer.from_pretrained(config.MURIL_MODEL)
            _model = AutoModel.from_pretrained(config.MURIL_MODEL)
            _model.eval()
            return True
        except Exception as exc:              # noqa: BLE001
            _load_failed = f"{type(exc).__name__}: {exc}"
            return False


def available() -> bool:
    return _load()


def status_note() -> Optional[str]:
    if not config.ENABLE_MURIL:
        return "muril: disabled by config"
    if _load_failed:
        return f"muril: unavailable, using word overlap ({_load_failed[:80]})"
    return None


def _embed(texts: List[str]):
    """Mean-pooled last hidden state, attention-masked. Standard sentence
    embedding for an encoder that was not trained with a pooling head."""
    enc = _tokenizer(texts, padding=True, truncation=True,
                     max_length=128, return_tensors="pt")
    with _torch.no_grad():
        out = _model(**enc).last_hidden_state
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    return _torch.nn.functional.normalize(pooled, p=2, dim=1)


_WORD = re.compile(r"\w+", re.UNICODE)


def _overlap(a: str, b: str) -> float:
    """Fallback. Jaccard over word sets - crude, but it is honest about being
    crude and it never crashes."""
    sa = {w.lower() for w in _WORD.findall(a or "")}
    sb = {w.lower() for w in _WORD.findall(b or "")}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def similarities(caption: str, titles: List[str]) -> List[float]:
    """Similarity of the caption against each evidence title, in [0, 1]."""
    if not titles:
        return []
    if not caption.strip():
        return [0.0] * len(titles)

    if _load():
        try:
            vecs = _embed([caption] + titles)
            sims = (vecs[1:] @ vecs[0]).tolist()
            # cosine is in [-1, 1]; squash to [0, 1] so it mixes cleanly with
            # the credibility score in evidence.rank
            return [max(0.0, min(1.0, (s + 1.0) / 2.0)) for s in sims]
        except Exception:                      # noqa: BLE001
            pass
    return [_overlap(caption, t) for t in titles]
