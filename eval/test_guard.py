import sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# stub the modules pipeline imports that need network / heavy deps
for name in ("app.evidence", "app.graph", "app.textmodel", "app.translate",
             "app.vision", "app.imagematch"):
    m = types.ModuleType(name)
    sys.modules[name] = m
sys.modules["app.vision"].QwenUnavailable = type("QwenUnavailable", (Exception,), {})

from app.pipeline import apply_guard, build_explanation, HEADLINES
from app.schemas import Evidence, ImageRead
from app import config

def ev(domain, cred, same=None, published=None, title=""):
    return Evidence(url=f"https://{domain}/x", domain=domain, title=title,
                    snippet="", credibility=cred, published=published,
                    same_photo=same)

NOTE = "Reported by 4 source(s) we trust: hindustantimes.com, indianexpress.com, ndtv.com."
FAILS = []

def case(label, got, want):
    ok = got == want
    print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    if not ok:
        print(f"        got  {got}")
        print(f"        want {want}")
        FAILS.append(label)

print("guard: photo silent, claim corroborated")
items = [ev("ndtv.com", .9, same=False), ev("bbc.com", .95, same=False)]
v, c, n = apply_guard("IN_CONTEXT", 0.82, items, None, read=ImageRead(), claim_support=4)
case("4 trusted outlets -> IN_CONTEXT capped at 0.7", (v, round(c, 2)), ("IN_CONTEXT", 0.7))
print("       notes:", n)

v, c, n = apply_guard("OUT_OF_CONTEXT", 0.9, items, None, read=ImageRead(), claim_support=4)
case("accusation with no photo basis -> claim decides", (v, round(c, 2)), ("IN_CONTEXT", 0.7))

v, c, n = apply_guard("IN_CONTEXT", 0.82, items, None, read=ImageRead(), claim_support=1)
case("only 1 outlet -> still not sure", v, "INSUFFICIENT_EVIDENCE")

v, c, n = apply_guard("IN_CONTEXT", 0.82, items, None, read=ImageRead(), claim_support=0)
case("no claim evidence -> still not sure", v, "INSUFFICIENT_EVIDENCE")

v, c, n = apply_guard("IN_CONTEXT", 0.40, items, None, read=ImageRead(), claim_support=4)
case("weak decider confidence floors at 0.55", round(c, 2), 0.55)

print("\nguard: the old paths must still work")
conf = [ev("bbc.com", .95, same=True)]
v, c, n = apply_guard("OUT_OF_CONTEXT", 0.9, conf, None, read=ImageRead(), claim_support=4)
case("photo CONFIRMED but undated -> verdict kept, conf capped",
     (v, round(c, 2)), ("OUT_OF_CONTEXT", 0.75))

old = ev("ddnews.gov.in", .9, same=True, published="2021-01-20")
v, c, n = apply_guard("OUT_OF_CONTEXT", 0.9, [old], old, read=ImageRead(), claim_support=0)
case("genuine recycling still accused", v, "OUT_OF_CONTEXT")

import datetime
today = datetime.date.today().isoformat()
fresh = ev("bbc.com", .95, same=True, published=today)
v, c, n = apply_guard("OUT_OF_CONTEXT", 0.9, [fresh], fresh, read=ImageRead(), claim_support=0)
case("photo published today cannot be recycled", v, "IN_CONTEXT")

v, c, n = apply_guard("OUT_OF_CONTEXT", 0.9, [old], old,
                      read=ImageRead(photo_kind="person_portrait"), claim_support=4)
case("portrait still spared", v, "INSUFFICIENT_EVIDENCE")

v, c, n = apply_guard("IN_CONTEXT", 0.8, [], None, read=ImageRead(), claim_support=4)
case("no evidence at all -> not sure, claim cannot rescue it",
     v, "INSUFFICIENT_EVIDENCE")

print("\nexplanation text")
e = build_explanation("IN_CONTEXT", None, claim_note=NOTE)
case("claim-only explanation does NOT say 'could not check this one'",
     "could not check this one" in e, False)
print("       ->", e[:200])
assert "unverified" in e, e

e2 = build_explanation("INSUFFICIENT_EVIDENCE", None, claim_note=NOTE)
case("genuine not-sure explanation unchanged", "could not check" in e2, True)

e3 = build_explanation("OUT_OF_CONTEXT", old)
case("recycling explanation still names the date", "January 2021" in e3, True)

print()
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
