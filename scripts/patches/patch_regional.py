"""Two real bugs: fields the model returns and we discard, and an Indian
misinformation detector that trusts no Indian-language newspaper.

Run from the repo root:  python3 scripts/patch_regional.py
Idempotent.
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


# ------------------------------------------------- 1. stop discarding the read
#
# The prompt asked for photo_kind and photo_box, the model returned both, and
# this function never copied them out of the parsed JSON. Everything built on
# top of them was therefore dead code: the crop never ran, so a screenshot that
# is half headline went to the reverse image search whole; and the portrait
# guard never fired, so a library picture of a politician was still being
# judged by the age rule it exists to disarm.
#
# Nothing was logged, because nothing failed. The fields were simply absent.
edit("app/vision.py",
     '''        notes=(d.get("notes") or "").strip(),
    )''',
     '''        notes=(d.get("notes") or "").strip(),
        photo_kind=(d.get("photo_kind") or "").strip(),
        photo_box=d.get("photo_box") or None,
    )''',
     "vision: carry photo_kind and photo_box out of the read")

# --------------------------------------------------- 2. trust the Indian press
#
# The claim search found sixteen pages reporting this Bengali story and rated
# none of them reliable, because the list it checks against had no Bengali
# newspaper in it - nor Tamil, Telugu, Malayalam, Marathi, Gujarati or Punjabi.
# Every Indian outlet we trusted published in English.
#
# For a project about misinformation forwarded in Indian languages that is not
# a tuning detail, it is the wrong instrument: the reporting that would confirm
# or refute a Bengali WhatsApp forward is overwhelmingly in Bengali. The scores
# sit slightly below the national English dailies, which reflects reach and
# correction practice rather than language, and the user-upload platforms stay
# where they are, below the floor.
edit("app/config.py",
     '''    # government and reference
    "pib.gov.in": 0.95,''',
     '''    # Indian-language press
    #
    # Bengali
    "anandabazar.com": 0.8, "bartamanpatrika.com": 0.7, "eisamay.com": 0.75,
    "sangbadpratidin.in": 0.7, "aajkaal.in": 0.7, "tv9bangla.com": 0.7,
    "abplive.com": 0.7, "zeenews.india.com": 0.65,
    # Hindi
    "jagran.com": 0.75, "bhaskar.com": 0.75, "amarujala.com": 0.75,
    "livehindustan.com": 0.75, "aajtak.in": 0.7, "ndtv.in": 0.8,
    "navbharattimes.indiatimes.com": 0.75,
    # Marathi
    "loksatta.com": 0.8, "maharashtratimes.com": 0.75, "esakal.com": 0.75,
    "lokmat.com": 0.7,
    # Tamil
    "thehindutamil.in": 0.85, "dinamani.com": 0.75, "dinamalar.com": 0.7,
    "vikatan.com": 0.7,
    # Telugu
    "eenadu.net": 0.75, "sakshi.com": 0.7, "ntnews.com": 0.7,
    # Malayalam
    "manoramaonline.com": 0.8, "mathrubhumi.com": 0.8, "madhyamam.com": 0.7,
    # Kannada
    "udayavani.com": 0.7, "vijayavani.net": 0.65,
    # Gujarati
    "divyabhaskar.co.in": 0.75, "gujaratsamachar.com": 0.7, "sandesh.com": 0.7,
    # Punjabi
    "jagbani.punjabkesari.in": 0.7, "ajitjalandhar.com": 0.7,
    # national English, previously missing
    "theprint.in": 0.8, "thefederal.com": 0.75,

    # government and reference
    "pib.gov.in": 0.95,''',
     "config: Indian-language newspapers")

print("done")
