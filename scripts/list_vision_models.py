"""List the vision models this OpenRouter key can actually use.

    python3 -m scripts.list_vision_models
    python3 -m scripts.list_vision_models --all     # not just Qwen

Guessing model slugs from documentation and blog posts does not work. The ids
differ in ways nothing warns you about - the 72B is "qwen2.5-vl-72b-instruct"
while the 7B is "qwen-2.5-vl-7b-instruct", with a hyphen - and a wrong slug
fails as a 404 only at the moment you need the fallback. OpenRouter publishes
the real list; ask it.

Pick from this output, put the ids in QWEN_FALLBACKS in .env, and confirm with
scripts/check_setup.py.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config                       # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="every vision model, not only Qwen")
    ap.add_argument("--free", action="store_true", help="free models only")
    args = ap.parse_args()

    if not config.OPENROUTER_API_KEY:
        raise SystemExit("OPENROUTER_API_KEY is empty in .env")

    import httpx
    r = httpx.get(f"{config.OPENROUTER_BASE}/models",
                  headers={"Authorization": f"Bearer {config.OPENROUTER_API_KEY}"},
                  timeout=30)
    r.raise_for_status()
    models = r.json().get("data", [])

    rows = []
    for m in models:
        mid = m.get("id", "")
        mods = (m.get("architecture") or {}).get("input_modalities") or []
        if "image" not in mods:
            # older entries describe modality as a single string
            if "image" not in str((m.get("architecture") or {}).get("modality", "")):
                continue
        if not args.all and "qwen" not in mid.lower():
            continue
        pricing = m.get("pricing") or {}
        try:
            pin = float(pricing.get("prompt", 0) or 0) * 1_000_000
            pout = float(pricing.get("completion", 0) or 0) * 1_000_000
        except (TypeError, ValueError):
            pin = pout = 0.0
        if args.free and (pin or pout):
            continue
        rows.append((mid, pin, pout, m.get("context_length") or 0))

    if not rows:
        print("No matching vision models found.")
        print("Try --all to see every vision model your key can reach.")
        return

    rows.sort(key=lambda t: (t[1] + t[2], t[0]))
    print(f"\n{len(rows)} vision model(s) available to this key:\n")
    print(f"  {'model id':52s} {'$/M in':>9s} {'$/M out':>9s} {'context':>9s}")
    print("  " + "-" * 82)
    for mid, pin, pout, ctx in rows:
        price = "free" if (pin == 0 and pout == 0) else f"{pin:9.2f} {pout:9.2f}"
        if price == "free":
            print(f"  {mid:52s} {'free':>19s} {ctx:9,d}")
        else:
            print(f"  {mid:52s} {price} {ctx:9,d}")

    current = config.QWEN_MODEL

    # Suggest proper vision-language models, not whatever is cheapest.
    #
    # Sorting by price alone put Qwen TEXT models and openrouter/auto at the
    # top - useless as a fallback for a pipeline whose first job is reading a
    # photograph. Models with "-vl-" in the id are the vision-language line,
    # and staying inside one family keeps behaviour predictable when the
    # fallback actually fires.
    family = current.split("/")[0]
    vl = [mid for mid, *_ in rows
          if mid != current and "-vl-" in mid and mid.startswith(family + "/")
          and ":" not in mid]
    others = vl or [mid for mid, *_ in rows if mid != current and ":" not in mid]
    print(f"\nprimary now : {current}"
          f"{'  (NOT in this list!)' if current not in [r[0] for r in rows] else ''}")
    if others:
        print("\nSuggested line for .env:\n")
        print("QWEN_FALLBACKS=" + ",".join(others[:3]))


if __name__ == "__main__":
    main()
