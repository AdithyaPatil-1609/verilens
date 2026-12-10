"""Checks every key and service, one at a time, and tells you exactly what to
fix. Run this before you demo anything.

    python scripts/check_setup.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config                                   # noqa: E402

OK, BAD, WARN = "  OK   ", "  FAIL ", "  WARN "
problems = []


def report(state, name, detail=""):
    print(f"{state}{name}" + (f"  -  {detail}" if detail else ""))


def check_env_file():
    p = Path(__file__).resolve().parent.parent / ".env"
    if p.exists():
        report(OK, ".env file found")
    else:
        report(BAD, ".env file missing", "run:  cp .env.example .env")
        problems.append("create .env")


def check_qwen():
    if not config.OPENROUTER_API_KEY:
        report(BAD, "Qwen / OpenRouter", "OPENROUTER_API_KEY is empty")
        problems.append("OpenRouter key - NOTHING works without this")
        return
    try:
        import httpx
        r = httpx.get(f"{config.OPENROUTER_BASE}/models",
                      headers={"Authorization": f"Bearer {config.OPENROUTER_API_KEY}"},
                      timeout=20)
        if r.status_code == 200:
            report(OK, "Qwen / OpenRouter", f"key valid, model {config.QWEN_MODEL}")

            # Check that every model in the fallback chain actually exists.
            #
            # A fallback nobody has ever exercised is not a fallback. Two of
            # these slugs were wrong - one model did not exist at all - and we
            # only found out when the primary rate-limited mid-demo and the
            # chain reported "every Qwen model failed". The model list is one
            # request; there is no excuse for discovering this live.
            try:
                known = {m.get("id") for m in r.json().get("data", [])}
            except Exception:                # noqa: BLE001
                known = set()
            if known:
                chain = [config.QWEN_MODEL] + config.QWEN_FALLBACKS
                missing = [m for m in chain if m not in known]
                if missing:
                    report(BAD, "Qwen fallback chain",
                           "not on OpenRouter: " + ", ".join(missing))
                    problems.append(
                        "Fix QWEN_FALLBACKS in .env - these model ids do not "
                        "exist: " + ", ".join(missing))
                else:
                    report(OK, "Qwen fallback chain",
                           f"{len(chain)} models, all available")
        elif r.status_code in (401, 403):
            report(BAD, "Qwen / OpenRouter", "key rejected")
            problems.append("OpenRouter key is wrong")
        else:
            report(WARN, "Qwen / OpenRouter", f"HTTP {r.status_code}")
    except Exception as exc:                 # noqa: BLE001
        report(WARN, "Qwen / OpenRouter", f"could not reach ({type(exc).__name__})")


def check_serpapi():
    if not config.SERPAPI_KEY:
        report(BAD, "Reverse image search", "SERPAPI_KEY is empty")
        problems.append("SerpAPI key - without it every answer is 'not sure'")
        return
    try:
        import httpx
        r = httpx.get("https://serpapi.com/account",
                      params={"api_key": config.SERPAPI_KEY}, timeout=20)
        if r.status_code == 200:
            d = r.json()
            left = d.get("total_searches_left", d.get("plan_searches_left", "?"))
            report(OK, "Reverse image search", f"{left} searches left")
            if isinstance(left, int) and left < 20:
                report(WARN, "  quota low", "save the rest for the demo")
        else:
            report(BAD, "Reverse image search", f"HTTP {r.status_code}")
            problems.append("SerpAPI key is wrong")
    except Exception as exc:                 # noqa: BLE001
        report(WARN, "Reverse image search", f"could not reach ({type(exc).__name__})")


def check_sarvam():
    if not config.SARVAM_API_KEY:
        report(WARN, "Sarvam", "no key - explanations stay in English")
        return
    try:
        import httpx
        r = httpx.post(f"{config.SARVAM_BASE}/translate",
                       headers={"api-subscription-key": config.SARVAM_API_KEY,
                                "Content-Type": "application/json"},
                       json={"input": "This photograph is older than the caption claims.",
                             "source_language_code": "en-IN",
                             "target_language_code": "hi-IN",
                             "model": config.SARVAM_MODEL},
                       timeout=25)
        if r.status_code == 200:
            t = (r.json() or {}).get("translated_text", "")
            report(OK, "Sarvam", f"translated: {t[:48]}")
        else:
            report(BAD, "Sarvam", f"HTTP {r.status_code}: {r.text[:120]}")
            problems.append("Sarvam key or model name")
    except Exception as exc:                 # noqa: BLE001
        report(WARN, "Sarvam", f"could not reach ({type(exc).__name__})")


def check_neo4j():
    if not config.ENABLE_GRAPH:
        report(WARN, "Neo4j AuraDB", "disabled or NEO4J_URI empty")
        return
    try:
        from neo4j import GraphDatabase
        drv = GraphDatabase.driver(config.NEO4J_URI,
                                   auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
        drv.verify_connectivity()
        with drv.session() as s:
            n = s.run("MATCH (n) RETURN count(n) AS n").single()["n"]
        report(OK, "Neo4j AuraDB", f"connected, {n} nodes")
        drv.close()
    except Exception as exc:                 # noqa: BLE001
        report(BAD, "Neo4j AuraDB", f"{type(exc).__name__}: {str(exc)[:110]}")
        problems.append("Neo4j - check the URI, password, and that the instance is awake")


def check_muril():
    if not config.ENABLE_MURIL:
        report(WARN, "MuRIL", "disabled; similarity falls back to word overlap")
        return
    try:
        import torch, transformers       # noqa: F401
        report(OK, "MuRIL", "torch and transformers installed")
    except ImportError as exc:
        report(WARN, "MuRIL", f"{exc.name} not installed; word overlap will be used")


def check_public_url():
    import os
    base = os.getenv("PUBLIC_BASE_URL", "")
    if not base:
        report(BAD, "PUBLIC_BASE_URL", "empty - the search API cannot fetch your uploads")
        problems.append("run `ngrok http 8000` and put the https URL in .env")
    elif "localhost" in base or "127.0.0.1" in base:
        report(BAD, "PUBLIC_BASE_URL", "points at localhost, which SerpAPI cannot reach")
        problems.append("PUBLIC_BASE_URL must be a public https URL")
    elif not base.startswith("https://"):
        report(WARN, "PUBLIC_BASE_URL", "not https - some APIs refuse plain http")
    else:
        report(OK, "PUBLIC_BASE_URL", base)


print("\nVeriLens setup check\n" + "-" * 60)
check_env_file()
check_qwen()
check_serpapi()
check_sarvam()
check_neo4j()
check_muril()
check_public_url()

print("-" * 60)
if problems:
    print(f"\n{len(problems)} thing(s) to fix:\n")
    for i, p in enumerate(problems, 1):
        print(f"  {i}. {p}")
    print()
    sys.exit(1)
print("\nEverything is wired up. Run:  uvicorn app.main:app --reload --port 8000\n")
