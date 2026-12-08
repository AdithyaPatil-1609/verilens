"""The trainable fusion head, plus temperature calibration.

This is the piece of the system that is actually TRAINED. Everything upstream of
it - Qwen, MuRIL - stays frozen. That is a deliberate choice and the reason the
whole project fits on a free GPU: you are training roughly 1,200 parameters
instead of 72 billion.

Calibration matters as much as accuracy here. A verification tool that says
"90% sure" and is right half the time is worse than useless, so after training
we fit a single temperature value on the validation split and report the
Expected Calibration Error before and after.
"""

from pathlib import Path
from typing import List, Optional, Tuple

CKPT = Path(__file__).resolve().parent / "fusion_head.pt"
LABELS = ["IN_CONTEXT", "OUT_OF_CONTEXT", "INSUFFICIENT_EVIDENCE"]


def build(n_features: int, hidden: int = 32):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(n_features, hidden),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(hidden, 16),
        nn.ReLU(),
        nn.Linear(16, len(LABELS)),
    )


class Head:
    """Wraps the trained network for use inside the live pipeline."""

    def __init__(self, model, temperature: float = 1.0):
        self.model = model
        self.temperature = max(temperature, 1e-3)

    def predict(self, read, items: List, earliest) -> Tuple[str, float]:
        import torch
        from .features import extract

        x = torch.tensor([extract(read, items, earliest)], dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(x) / self.temperature
            probs = torch.softmax(logits, dim=1)[0]
        idx = int(probs.argmax())
        return LABELS[idx], float(probs[idx])


def load_head() -> Optional[Head]:
    """Returns None if nothing has been trained yet - the pipeline then falls
    back to Qwen's own judgement and says so in the response."""
    if not CKPT.exists():
        return None
    import torch
    from .features import N_FEATURES

    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = build(N_FEATURES, blob.get("hidden", 32))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return Head(model, blob.get("temperature", 1.0))


def save_head(model, temperature: float, hidden: int, metrics: dict) -> None:
    import torch
    torch.save({
        "state_dict": model.state_dict(),
        "temperature": float(temperature),
        "hidden": int(hidden),
        "labels": LABELS,
        "metrics": metrics,
    }, CKPT)
