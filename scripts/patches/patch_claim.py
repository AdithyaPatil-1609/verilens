"""When the photograph cannot be traced, let the CLAIM decide.

Run from the repo root:  python3 scripts/patch_claim.py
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


# ----------------------------------------------------------------- config.py
edit("app/config.py",
     'CLAIM_KEEP = int(os.getenv("CLAIM_KEEP", "4"))',
     '''CLAIM_KEEP = int(os.getenv("CLAIM_KEEP", "4"))

# How many trusted outlets must independently report the claim before the
# claim channel is allowed to decide on its own.
#
# This system asks two separate questions: where did this PHOTOGRAPH come
# from, and is anyone credible reporting this CLAIM. The photograph is the
# stronger evidence, so it answers first. But when it is silent - no page we
# checked carried the same picture, so there is no older copy and no date -
# answering "not sure" throws away the other half of what we retrieved. A real
# Bengali assembly report was called "Not sure" while four outlets we trust,
# Hindustan Times and Indian Express among them, were carrying the same story.
#
# One outlet is not corroboration; it can be the same wire copy. Two
# independent ones is the floor a newsroom uses, so it is the floor here.
CLAIM_CORROBORATION_MIN = int(os.getenv("CLAIM_CORROBORATION_MIN", "2"))

# A verdict reached on the claim alone is weaker than one that traced the
# photograph, and the number must say so. It can never read as certain.
CLAIM_ONLY_CONFIDENCE_CAP = float(os.getenv("CLAIM_ONLY_CONFIDENCE_CAP", "0.7"))''',
     "config: corroboration floor + confidence cap")

# --------------------------------------------------------------- pipeline.py
edit("app/pipeline.py",
     '''    "PORTRAIT": (''',
     '''    # The photograph could not be settled, but the story was independently
    # reported. Say exactly that - which half we verified and which we did
    # not - rather than implying we checked the picture.
    "CLAIM_ONLY": (
        "We could not trace this photograph. No page we checked carried the "
        "same picture, so we cannot tell you where it was first published. "
        "The story itself does check out: {claim} On the reporting we can "
        "see, this post describes a real event - but treat the picture as "
        "unverified."
    ),
    "PORTRAIT": (''',
     "pipeline: CLAIM_ONLY template")

edit("app/pipeline.py",
     '''    if earliest is None:
        base = TEMPLATES["INSUFFICIENT_EVIDENCE"]''',
     '''    # Decided on the claim alone: the photograph was never settled, so there
    # is no earliest page to name. Do not fall through to "we could not check
    # this one" - we could, and did, check half of it.
    if earliest is None and verdict == "IN_CONTEXT" and claim_note:
        return TEMPLATES["CLAIM_ONLY"].format(claim=claim_note)

    if earliest is None:
        base = TEMPLATES["INSUFFICIENT_EVIDENCE"]''',
     "pipeline: explanation for a claim-only verdict")

edit("app/pipeline.py",
     '''        if verdict != "INSUFFICIENT_EVIDENCE":
            notes.append("guard: no dated page from a source we trust")
            return "INSUFFICIENT_EVIDENCE", min(confidence, 0.5), notes''',
     '''        # The photograph is silent. Hand the question to the claim.
        #
        # Nothing we fetched carries this picture, so there is no older copy,
        # no first publication and no date - the recycling rule has nothing to
        # stand on, in either direction. That is not the same as knowing
        # nothing: we also ran an ordinary web search for the claim itself,
        # and that search has its own evidence.
        #
        # When enough outlets we trust are independently reporting the same
        # story, the honest answer is that the story checks out and the
        # picture does not, and the explanation says both in those words. The
        # confidence is capped well below a photograph-backed verdict, because
        # it is a weaker finding and the number has to show it.
        if claim_support >= config.CLAIM_CORROBORATION_MIN:
            notes.append(
                f"guard: photograph not traceable, but {claim_support} "
                f"trusted outlets report this claim")
            return ("IN_CONTEXT",
                    min(max(confidence, 0.55), config.CLAIM_ONLY_CONFIDENCE_CAP),
                    notes)

        if verdict != "INSUFFICIENT_EVIDENCE":
            notes.append("guard: no dated page from a source we trust")
            return "INSUFFICIENT_EVIDENCE", min(confidence, 0.5), notes''',
     "pipeline: claim channel decides when the photo is silent")

# The guard's docstring claims two powers. It now has three, and a docstring
# that lies about what the code does is worse than no docstring at all.
edit("app/pipeline.py",
     '''    """Two powers, and only two.''',
     '''    """Three powers, and only three.''',
     "pipeline: guard docstring count")

edit("app/pipeline.py",
     '''    Everything else leaves the decider's answer alone.
    """''',
     '''    3. When the photograph channel produced nothing at all - no page carried
       the same picture, so there is no first publication and no date - it may
       answer from the claim channel instead, which is separate evidence from
       a separate search. That verdict is capped at CLAIM_ONLY_CONFIDENCE_CAP
       and its explanation states plainly that the picture is unverified.

    Everything else leaves the decider's answer alone.
    """''',
     "pipeline: guard docstring power 3")

# Diagnostics: say what the decider said BEFORE the guard touched it, so a
# wrong answer can be traced to the model or to the guard, not guessed at.
edit("app/pipeline.py",
     '''    verdict, confidence, guard_notes = apply_guard(
        verdict, confidence, items, earliest,
        read=read, claim_support=len(claim_items))''',
     '''    raw_verdict, raw_confidence = verdict, confidence
    verdict, confidence, guard_notes = apply_guard(
        verdict, confidence, items, earliest,
        read=read, claim_support=len(claim_items))
    if (raw_verdict, round(raw_confidence, 2)) != (verdict, round(confidence, 2)):
        degraded.append(f"decider said {raw_verdict} {raw_confidence:.0%}, "
                        f"guard returned {verdict} {confidence:.0%}")''',
     "pipeline: report the pre-guard verdict")

# A claim-only verdict is not the same finding as a traced photograph, and the
# headline is the one line most people read. Say which one it is.
edit("app/pipeline.py",
     '''        headline=HEADLINES[verdict],''',
     '''        headline=("Story checks out"
                  if (verdict == "IN_CONTEXT" and earliest is None)
                  else HEADLINES[verdict]),''',
     "pipeline: distinct headline for a claim-only verdict")

print("done")
