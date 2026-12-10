"""Point PUBLIC_BASE_URL at whatever ngrok is currently serving.

    python3 -m scripts.set_tunnel

Why this exists. The reverse image search API fetches the uploaded photo over
the internet, so it cannot see localhost - it needs a public address, which is
what the tunnel provides. A free ngrok URL is different every time ngrok
starts, so an address written into .env yesterday is dead today. Nothing
crashes when that happens: SerpAPI simply fails to fetch the image, returns no
matches, and every single verdict becomes "not sure". It looks exactly like a
broken detector and it is the single most wasteful way to lose an hour.

ngrok publishes its own state on http://127.0.0.1:4040, so there is no reason
to read the URL off the terminal and retype it. Run this after starting ngrok
and before starting the server.
"""

import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_API = "http://127.0.0.1:4040/api/tunnels"


def current_tunnel() -> str:
    try:
        with urllib.request.urlopen(LOCAL_API, timeout=3) as r:
            data = json.load(r)
    except urllib.error.URLError:
        raise SystemExit(
            "Could not reach ngrok on 127.0.0.1:4040.\n"
            "Start it first, in its own terminal:\n\n"
            "    ngrok http 8000\n")
    except Exception as exc:                      # noqa: BLE001
        raise SystemExit(f"Could not read ngrok's status: {exc}")

    https = [t["public_url"] for t in data.get("tunnels", [])
             if t.get("public_url", "").startswith("https://")]
    if not https:
        raise SystemExit(
            "ngrok is running but has no https tunnel.\n"
            "It should be forwarding to http://localhost:8000.")
    return https[0].rstrip("/")


def write(url: str) -> list:
    """Set PUBLIC_BASE_URL in every env file we have, so the two cannot drift."""
    touched = []
    for name in (".env", ".env.local"):
        p = ROOT / name
        if not p.exists():
            continue
        lines, found = [], False
        for line in p.read_text(encoding="utf-8").splitlines():
            if re.match(r"\s*#?\s*PUBLIC_BASE_URL\s*=", line):
                lines.append(f"PUBLIC_BASE_URL={url}")
                found = True
            else:
                lines.append(line)
        if not found:
            lines.append(f"PUBLIC_BASE_URL={url}")
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        touched.append(name)
    if not touched:
        raise SystemExit("No .env file found. Copy .env.example to .env first.")
    return touched


def main() -> None:
    url = current_tunnel()
    touched = write(url)
    print(f"tunnel   {url}")
    print(f"written  {', '.join(touched)}")
    print("\nNow start (or restart) the server so it reads the new value:")
    print("    uvicorn app.main:app --reload --port 8000")
    print("\nKeep the ngrok terminal open. Close it and this URL dies.")


if __name__ == "__main__":
    main()
