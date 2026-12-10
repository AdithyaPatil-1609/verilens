"""In-place edits to app/vision.py, app/config.py and app/pipeline.py.
Run from the repo root:  python3 scripts/patch_speed.py
Idempotent: it refuses to apply an edit twice.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def edit(rel, old, new, label):
    p = ROOT / rel
    s = p.read_text()
    if new in s:
        print(f"  skip  {label} (already applied)")
        return
    if s.count(old) != 1:
        print(f"  FAIL  {label}: found {s.count(old)} matches, expected 1")
        sys.exit(1)
    p.write_text(s.replace(old, new))
    print(f"  ok    {label}")


# ----------------------------------------------------------------- config.py
edit("app/config.py",
     'QWEN_RETRY_SLEEP_S = float(os.getenv("QWEN_RETRY_SLEEP_S", "2.0"))',
     '''QWEN_RETRY_SLEEP_S = float(os.getenv("QWEN_RETRY_SLEEP_S", "2.0"))

# How long one attempt at one model may take before we give up on it.
#
# httpx was given REQUEST_TIMEOUT_S (45s), which is the budget for the WHOLE
# check, so a single hung model could eat all of it and leave nothing for the
# other five stages. Measured on a Bengali news card, reading alone took 32.2
# of 56 seconds because the primary had to fail twice first. One attempt gets
# this much and no more; the chain then moves on.
QWEN_ATTEMPT_TIMEOUT_S = float(os.getenv("QWEN_ATTEMPT_TIMEOUT_S", "18"))

# The judging step is pure text - it reads the caption and the list of pages
# we retrieved and picks a verdict. It never sees the image. Sending that to
# the same 235-billion-parameter model we use for reading cost 13.3 seconds
# for a job a far smaller model does as well, so it gets its own model.
QWEN_JUDGE_MODEL = os.getenv("QWEN_JUDGE_MODEL",
                             "qwen/qwen3-vl-30b-a3b-instruct")''',
     "config: attempt timeout + judge model")

# ----------------------------------------------------------------- vision.py
OLD_CHAT = '''LAST_MODEL_USED = ""

# Worth another attempt: the provider is busy or briefly broken, not refusing us.
_RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504}


async def _chat(messages: List[dict], max_tokens: int = 900) -> str:
    """Ask Qwen, dropping to a smaller model rather than giving up.

    Order: the primary model, retried once after a short pause because a 429 is
    usually momentary, then each fallback in turn. A 401 or 402 means the key is
    wrong or out of credit, and no amount of retrying fixes that, so those stop
    immediately with the real message.
    """
    global LAST_MODEL_USED
    import asyncio
    import httpx

    chain = [config.QWEN_MODEL] + [m for m in config.QWEN_FALLBACKS
                                   if m != config.QWEN_MODEL]
    attempts: List[str] = []

    async with httpx.AsyncClient(timeout=config.REQUEST_TIMEOUT_S) as client:
        for i, model in enumerate(chain):
            for attempt in (1, 2):          # one retry per model
                try:
                    r = await client.post(
                        f"{config.OPENROUTER_BASE}/chat/completions",
                        headers=_headers(),
                        json={"model": model, "messages": messages,
                              "max_tokens": max_tokens, "temperature": 0.1},
                    )
                except Exception as exc:    # noqa: BLE001 - network blip
                    attempts.append(f"{model}: {type(exc).__name__}")
                    break

                if r.status_code < 400:
                    LAST_MODEL_USED = model
                    data = r.json()
                    return data["choices"][0]["message"]["content"]

                attempts.append(f"{model}: {r.status_code}")

                if r.status_code in (401, 402, 403):
                    raise QwenUnavailable(
                        f"OpenRouter {r.status_code} - check OPENROUTER_API_KEY "
                        f"and your credit balance: {r.text[:200]}")

                if r.status_code in _RETRYABLE and attempt == 1 and i == 0:
                    await asyncio.sleep(config.QWEN_RETRY_SLEEP_S)
                    continue
                break                        # move to the next model

    raise QwenUnavailable("every Qwen model failed - " + "; ".join(attempts))'''

NEW_CHAT = '''LAST_MODEL_USED = ""

# The model that answered last time, per job.
#
# OpenRouter routes to third-party providers, and a provider can rate-limit a
# popular model for hours rather than seconds. Walking the chain from the top
# on every call means paying for a dead model twice - once for the attempt,
# once for the retry - on every single check. Measured on a Bengali news card
# that was a large part of a 32-second read.
#
# So once a model answers, the next call of the same job starts from it. The
# chain behind it is unchanged, so a model that dies mid-demo still falls
# through exactly as before; we just stop re-learning the same bad news.
# Reading and judging keep separate slots: judging runs on a deliberately
# smaller model and must never become the model that reads screenshots.
_STICKY: dict = {}

# Worth another attempt: the provider is busy or briefly broken, not refusing us.
_RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504}


async def _chat(messages: List[dict], max_tokens: int = 900,
                prefer: str = "", slot: str = "read") -> str:
    """Ask Qwen, dropping to a smaller model rather than giving up.

    Order: the model named by the caller, then whichever model answered this
    job last, then the primary, then each fallback. The first model is retried
    once after a short pause because a 429 is usually momentary. A 401 or 402
    means the key is wrong or out of credit, and no amount of retrying fixes
    that, so those stop immediately with the real message.

    Each attempt is capped at QWEN_ATTEMPT_TIMEOUT_S. The client-wide timeout
    is the budget for the whole request, so without a per-attempt cap one hung
    model can spend every second the check had.
    """
    global LAST_MODEL_USED
    import asyncio
    import httpx

    chain: List[str] = []
    for m in [prefer, _STICKY.get(slot), config.QWEN_MODEL,
              *config.QWEN_FALLBACKS]:
        if m and m not in chain:
            chain.append(m)
    attempts: List[str] = []

    async with httpx.AsyncClient(timeout=config.REQUEST_TIMEOUT_S) as client:
        for i, model in enumerate(chain):
            for attempt in (1, 2):          # one retry per model
                try:
                    r = await asyncio.wait_for(
                        client.post(
                            f"{config.OPENROUTER_BASE}/chat/completions",
                            headers=_headers(),
                            json={"model": model, "messages": messages,
                                  "max_tokens": max_tokens,
                                  "temperature": 0.1}),
                        timeout=config.QWEN_ATTEMPT_TIMEOUT_S)
                except asyncio.TimeoutError:
                    attempts.append(
                        f"{model}: no answer in "
                        f"{config.QWEN_ATTEMPT_TIMEOUT_S:.0f}s")
                    break
                except Exception as exc:    # noqa: BLE001 - network blip
                    attempts.append(f"{model}: {type(exc).__name__}")
                    break

                if r.status_code < 400:
                    LAST_MODEL_USED = model
                    _STICKY[slot] = model
                    data = r.json()
                    return data["choices"][0]["message"]["content"]

                attempts.append(f"{model}: {r.status_code}")

                if r.status_code in (401, 402, 403):
                    raise QwenUnavailable(
                        f"OpenRouter {r.status_code} - check OPENROUTER_API_KEY "
                        f"and your credit balance: {r.text[:200]}")

                if r.status_code in _RETRYABLE and attempt == 1 and i == 0:
                    await asyncio.sleep(config.QWEN_RETRY_SLEEP_S)
                    continue
                break                        # move to the next model

    raise QwenUnavailable("every Qwen model failed - " + "; ".join(attempts))'''

edit("app/vision.py", OLD_CHAT, NEW_CHAT, "vision: sticky model + attempt cap")

edit("app/vision.py",
     'content = await _chat([{"role": "user", "content": prompt}], max_tokens=500)',
     'content = await _chat([{"role": "user", "content": prompt}], max_tokens=500,\n'
     '                          prefer=config.QWEN_JUDGE_MODEL, slot="judge")',
     "vision: judge uses the small model")

print("done")
