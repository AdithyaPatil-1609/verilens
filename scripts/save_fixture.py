"""Freeze a live verification into fixtures/demo_cases.json.

Why this exists. On review day the demo depends on four things outside your
control: the college wifi, the ngrok tunnel, SerpAPI not being rate-limited,
and OpenRouter not throttling the model. Any one of them fails and you are
standing in front of your guide with a spinner. A prepared case answers from
disk in milliseconds, needs no network at all, and is keyed on the photograph's
perceptual hash so it only ever fires for an image you deliberately saved.

This is not faking a result. The answer stored is the answer the real pipeline
produced, with every piece of evidence it actually retrieved. Say so if asked:
"these three are cached runs so the demo does not depend on the wifi; here is
the same thing live" - then run a fourth image live. That is a normal
engineering precaution and it reads as preparation, not deception.

    # save a case (runs the real pipeline, needs your keys and the tunnel)
    python3 -m scripts.save_fixture demo1.png --url https://xxx.ngrok-free.dev

    # see what is saved
    python3 -m scripts.save_fixture --list

    # drop one
    python3 -m scripts.save_fixture --remove p3f2a1...
"""

import argparse
import asyncio
import json
import mimetypes
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, pipeline          # noqa: E402
from app.graph import phash               # noqa: E402

FIXTURES = ROOT / "fixtures" / "demo_cases.json"
KEEP = ("_README", "_HOW_TO_GET_A_PHASH")


def load() -> dict:
    try:
        return json.loads(FIXTURES.read_text())
    except Exception:                      # noqa: BLE001
        return {}


def save(data: dict) -> None:
    FIXTURES.parent.mkdir(parents=True, exist_ok=True)
    FIXTURES.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def show(data: dict) -> None:
    cases = {k: v for k, v in data.items() if k not in KEEP}
    if not cases:
        print("No saved cases yet.")
        return
    print(f"{len(cases)} saved case(s):\n")
    for h, r in cases.items():
        label = r.get("_label", "")
        print(f"  {h}")
        print(f"    verdict    {r.get('verdict')}  ({r.get('confidence')})")
        print(f"    headline   {r.get('headline')}")
        if label:
            print(f"    note       {label}")
        ev = r.get("evidence") or []
        if ev:
            print(f"    evidence   {len(ev)} pages, earliest shown: "
                  f"{ev[0].get('domain')} {ev[0].get('published')}")
        print()


async def capture(path: Path, public_url: str, label: str) -> None:
    if not path.exists():
        raise SystemExit(f"No such file: {path}")

    data = path.read_bytes()
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    h = phash(data)

    print(f"file      {path.name}  ({len(data)/1000:.0f} kB)")
    print(f"phash     {h}")

    # Never let a previously saved fixture answer while we are recording one.
    config.DEMO_MODE = False

    if not public_url:
        public_url = config.PUBLIC_BASE_URL
    if not public_url:
        raise SystemExit(
            "No public URL. The search API fetches your image over the internet, "
            "so it cannot see localhost.\n"
            "Start ngrok, then pass --url https://your-id.ngrok-free.dev")

    # The uploads folder is what the app serves at /uploads/<name>, so put the
    # file there and hand the search API the same URL the live app would.
    uploads = ROOT / "uploads"
    uploads.mkdir(exist_ok=True)
    served = uploads / f"fixture_{h}{path.suffix or '.png'}"
    served.write_bytes(data)
    image_url = f"{public_url.rstrip('/')}/uploads/{served.name}"
    print(f"image url {image_url}")
    print("\nrunning the real pipeline ...\n")

    result = await pipeline.verify(data, mime, image_url, force_live=True)

    print(f"  verdict     {result.verdict}")
    print(f"  confidence  {result.confidence}")
    print(f"  headline    {result.headline}")
    print(f"  evidence    {len(result.evidence)} pages")
    for note in result.degraded:
        print(f"  note        {note}")

    if result.verdict == "INSUFFICIENT_EVIDENCE":
        print("\nThis came back INSUFFICIENT_EVIDENCE. Saving it would freeze a "
              "shrug into your demo.\nFix the live run first, then save.")
        raise SystemExit(1)

    payload = json.loads(result.model_dump_json())
    payload["source"] = "fixture"
    payload["_label"] = label or path.name
    payload["_saved_from"] = path.name

    store = load()
    store.setdefault("_README", (
        "Prepared demo cases. Each key is a photograph's perceptual hash; the "
        "value is a full Result the real pipeline produced. With DEMO_MODE=true "
        "these answer instantly and offline. Written by scripts/save_fixture.py."))
    store[h] = payload
    save(store)

    print(f"\nsaved to {FIXTURES}")
    print(f"{len([k for k in store if k not in KEEP])} case(s) stored")
    print("\nCheck it: set DEMO_MODE=true, restart the server, upload the same "
          "image.\nThe footer should say the answer came from a fixture, and it "
          "should be instant.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", type=Path, help="image to run and save")
    ap.add_argument("--url", default="", help="public base URL (ngrok https://...)")
    ap.add_argument("--label", default="", help="a note to yourself about this case")
    ap.add_argument("--list", action="store_true", help="show saved cases")
    ap.add_argument("--remove", metavar="PHASH", help="delete one saved case")
    args = ap.parse_args()

    if args.list:
        show(load())
        return

    if args.remove:
        store = load()
        if store.pop(args.remove, None) is None:
            raise SystemExit(f"No case with hash {args.remove}")
        save(store)
        print(f"removed {args.remove}")
        return

    if not args.image:
        raise SystemExit("Give an image to save, or --list / --remove.")

    asyncio.run(capture(args.image, args.url, args.label))


if __name__ == "__main__":
    main()
