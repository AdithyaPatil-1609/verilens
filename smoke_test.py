"""Checks the parts that do not need torch, a GPU or an API key.
Run this first on any machine:   python smoke_test.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

fails = []


def check(name, fn):
    try:
        fn()
        print(f"  PASS  {name}")
    except AssertionError as e:
        print(f"  FAIL  {name}: {e}")
        fails.append(name)
    except Exception as e:                   # noqa: BLE001
        print(f"  ERROR {name}: {type(e).__name__}: {e}")
        fails.append(name)


print("\nevidence helpers")

from app.evidence import credibility, domain_of, parse_date, earliest_credible, rank  # noqa: E402
from app.schemas import Evidence, ImageRead  # noqa: E402

check("domain_of strips www",
      lambda: (_ for _ in ()).throw(AssertionError("bad"))
      if domain_of("https://www.reuters.com/a/b") != "reuters.com" else None)

check("credibility: known outlet",
      lambda: None if credibility("reuters.com") == 1.0 else
      (_ for _ in ()).throw(AssertionError("reuters should be 1.0")))

check("credibility: unknown site is low",
      lambda: None if credibility("random-blog.xyz") < 0.5 else
      (_ for _ in ()).throw(AssertionError("unknown site scored too high")))

check("credibility: gov.in trusted",
      lambda: None if credibility("mygov.gov.in") >= 0.85 else
      (_ for _ in ()).throw(AssertionError("gov.in should be trusted")))


def _dates():
    assert parse_date("published 2019-08-15") == "2019-08-15", "iso"
    assert parse_date("15/08/2019") == "2019-08-15", "dd/mm/yyyy"
    assert parse_date("15 August 2019") == "2019-08-15", "d Month yyyy"
    assert parse_date("August 15, 2019") == "2019-08-15", "Month d, yyyy"
    assert parse_date("no date in here") is None, "should be None"
    assert parse_date(None, "", "2021-01-02") == "2021-01-02", "skips empties"


check("parse_date handles four formats", _dates)


def _iso_timestamps():
    """The format every CMS actually emits.

    Regression test. The pattern originally ended in \b, and there is no word
    boundary between the "3" and the "T" in 2024-04-03T10:22:00Z, so every
    machine-readable publication date on the web silently failed to parse.
    Nothing crashed - dates just came back None, earliest_credible() could never
    fire, and every verdict degraded to INSUFFICIENT_EVIDENCE.
    """
    assert parse_date("2024-04-03T10:22:00Z") == "2024-04-03", "iso Z"
    assert parse_date("2024-04-03T10:22:00+05:30") == "2024-04-03", "iso offset"
    assert parse_date("1998-01-01") is None, "before 2000 is implausible"


check("parse_date handles ISO-8601 timestamps", _iso_timestamps)


def _url_dates():
    """News sites bury the date in the URL path, and Google Lens gives us the
    URL even when it gives us nothing else."""
    assert parse_date("https://indianexpress.com/article/india/2023/06/12/slug/") == "2023-06-12"
    assert parse_date("https://www.thehindu.com/news/national/2024/04/story.ece") == "2024-04-01"
    assert parse_date("https://www.bbc.com/news/world-asia-india-65312345") is None, "id is not a date"


check("parse_date reads dates out of news URLs", _url_dates)


def _page_dates():
    from app.evidence import date_from_html
    cases = [
        ('{"datePublished":"2023-06-12T08:00:00+05:30"}', "2023-06-12"),
        ('<meta property="article:published_time" content="2016-07-15T12:00:00Z">', "2016-07-15"),
        ('<meta content="2024-04-03T01:00:00Z" property="article:published_time">', "2024-04-03"),
        ("<meta name='pubdate' content='2020-02-24T09:00:00Z'>", "2020-02-24"),
        ('<time datetime="2021-08-27">27 Aug 2021</time>', "2021-08-27"),
        ("<html><body>nothing</body></html>", None),
    ]
    for html, want in cases:
        got = date_from_html(html)
        assert got == want, f"{html[:40]!r} -> {got}, wanted {want}"


check("date_from_html reads the five common date metadata shapes", _page_dates)


def _platforms_below_floor():
    """A photograph showing up on YouTube or Facebook says nothing about where
    it came from - those are where recycled photographs spread. They must sit
    below CREDIBILITY_FLOOR so they can never win the earliest-source rule."""
    from app import config
    from app.evidence import credibility
    for dom in ("youtube.com", "facebook.com", "x.com", "instagram.com",
                "reddit.com", "pinterest.com"):
        c = credibility(dom)
        assert c < config.CREDIBILITY_FLOOR, f"{dom} scored {c}, floor is {config.CREDIBILITY_FLOOR}"
    assert credibility("reuters.com") >= config.CREDIBILITY_FLOOR, "reuters must clear the floor"
    assert credibility("fullfact.org") >= config.CREDIBILITY_FLOOR, "fact-checkers must clear the floor"


check("upload platforms stay below the credibility floor", _platforms_below_floor)


def _earliest():
    items = [
        Evidence(url="https://reuters.com/x", domain="reuters.com",
                 published="2019-03-01", credibility=1.0),
        Evidence(url="https://viral.xyz/y", domain="viral.xyz",
                 published="2015-01-01", credibility=0.2),   # older but untrusted
        Evidence(url="https://bbc.com/z", domain="bbc.com",
                 published="2021-07-07", credibility=0.95),
    ]
    e = earliest_credible(items)
    assert e is not None, "should find one"
    assert e.domain == "reuters.com", f"picked {e.domain}, should skip the untrusted older page"


check("earliest_credible ignores untrusted older pages", _earliest)


def _rank():
    items = [
        Evidence(url="a", domain="a.com", similarity=0.9, credibility=0.2),
        Evidence(url="b", domain="reuters.com", similarity=0.5, credibility=1.0),
    ]
    out = rank(items, keep=2)
    assert out[0].domain == "reuters.com", "trust should outweigh a slightly better text match"


check("rank mixes similarity and trust", _rank)


print("\nfeature extraction")

from train.features import extract, FEATURE_NAMES, N_FEATURES  # noqa: E402


def _feat_shape():
    read = ImageRead(caption_text="Floods in our city today!", claimed_time="today")
    items = [Evidence(url="u", domain="reuters.com", published="2016-05-05",
                      credibility=1.0, similarity=0.4)]
    f = extract(read, items, items[0], 0.3)
    assert len(f) == N_FEATURES == len(FEATURE_NAMES), \
        f"got {len(f)} features, FEATURE_NAMES has {len(FEATURE_NAMES)}"
    assert all(isinstance(v, float) for v in f), "all features must be float"
    assert all(0.0 <= v <= 1.0 for v in f), f"features must be in [0,1]: {f}"


check("extract returns N floats in [0,1]", _feat_shape)


def _feat_signal():
    """The core signal: an old photo with a 'today' claim must score high on
    age_vs_claim_gap; a fresh photo with the same claim must not."""
    i = FEATURE_NAMES.index("age_vs_claim_gap")
    old = ImageRead(caption_text="Happening today in our city", claimed_time="today")
    ev_old = Evidence(url="u", domain="reuters.com", published="2014-01-01",
                      credibility=1.0, similarity=0.4)
    ev_new = Evidence(url="u", domain="reuters.com", published="2026-11-01",
                      credibility=1.0, similarity=0.4)
    a = extract(old, [ev_old], ev_old)[i]
    b = extract(old, [ev_new], ev_new)[i]
    assert a > b, f"old photo should score higher ({a:.3f}) than new ({b:.3f})"
    assert a > 0.5, f"a 12-year-old photo claimed as today should be > 0.5, got {a:.3f}"


check("age_vs_claim_gap separates old from new", _feat_signal)


print("\nbootstrap dataset")

from train.make_dataset import bootstrap  # noqa: E402


def _bootstrap():
    rows = bootstrap(300, seed=1)
    assert len(rows) == 300, "wrong count"
    labels = {r["label"] for r in rows}
    assert labels == {"IN_CONTEXT", "OUT_OF_CONTEXT", "INSUFFICIENT_EVIDENCE"}, \
        f"missing classes: {labels}"
    assert all(len(r["features"]) == N_FEATURES for r in rows), "feature length mismatch"
    assert all(all(0.0 <= v <= 1.0 for v in r["features"]) for r in rows), "out of range"
    assert all(r["source"] == "bootstrap" for r in rows), "must be tagged bootstrap"


check("bootstrap produces valid rows in all 3 classes", _bootstrap)


def _separable():
    """If the synthetic data were not separable at all, a failure to train would
    tell you nothing. Check a single feature already carries signal."""
    rows = bootstrap(600, seed=2)
    i = FEATURE_NAMES.index("cred_earliest")
    ins = [r["features"][i] for r in rows if r["label"] == "INSUFFICIENT_EVIDENCE"]
    oth = [r["features"][i] for r in rows if r["label"] != "INSUFFICIENT_EVIDENCE"]
    assert sum(ins) / len(ins) < sum(oth) / len(oth), "no signal in cred_earliest"


check("bootstrap data is actually separable", _separable)


print("\nimage hashing")

from app.graph import phash, hamming, bands, NEAR_DUPLICATE_BITS  # noqa: E402


def _imgs():
    import io
    from PIL import Image
    im = Image.new("RGB", (240, 180))
    for x in range(240):
        for y in range(180):
            im.putpixel((x, y), ((x * 3) % 256, (y * 5) % 256, (x + y) % 256))
    b1 = io.BytesIO(); im.save(b1, "JPEG", quality=95)
    b2 = io.BytesIO(); im.resize((120, 90)).save(b2, "JPEG", quality=55)
    other = Image.new("RGB", (240, 180), (250, 250, 250))
    b3 = io.BytesIO(); other.save(b3, "JPEG")
    return b1.getvalue(), b2.getvalue(), b3.getvalue()


def _phash_near():
    """A perceptual hash is compared by Hamming distance, not equality - a
    couple of bits always move under rescaling. What must hold is that the
    same photo stays CLOSE and a different photo stays far."""
    a, b, c = _imgs()
    ha, hb, hc = phash(a), phash(b), phash(c)
    d_same = hamming(ha, hb)
    d_diff = hamming(ha, hc)
    assert d_same <= NEAR_DUPLICATE_BITS, \
        f"same photo drifted {d_same} bits, over the {NEAR_DUPLICATE_BITS} threshold"
    assert d_diff > NEAR_DUPLICATE_BITS, \
        f"different photos only {d_diff} bits apart - threshold is too loose"


check("phash keeps the same photo close after resize", _phash_near)


def _bands_match():
    """The graph finds a re-forwarded copy by shared bands, so at least one
    band must survive the drift - otherwise the reuse count silently breaks."""
    a, b, c = _imgs()
    ba, bb, bc = bands(phash(a)), bands(phash(b)), bands(phash(c))
    assert set(ba) & set(bb), "no band survived a resize - near-duplicate lookup is broken"
    assert not (set(ba) & set(bc)), "different photos should not share a band"


check("band keys survive a resize", _bands_match)


print("\nexplanation templates")

from app.pipeline import build_explanation, apply_guard  # noqa: E402


def _explain():
    e = Evidence(url="u", domain="reuters.com", published="2016-05-05",
                 title="Floods hit southern Thailand", credibility=1.0)
    txt = build_explanation("OUT_OF_CONTEXT", e)
    assert "reuters.com" in txt, "must name the real source"
    assert "2016" in txt, "must give the real date"
    assert "Floods hit southern Thailand" in txt, "must quote the real title"

    none_txt = build_explanation("OUT_OF_CONTEXT", None)
    assert "could not check" in none_txt.lower(), \
        "with no evidence it must fall back to the not-sure wording"


check("explanation only interpolates retrieved facts", _explain)


def _guard():
    strong = [Evidence(url="u", domain="reuters.com", published="2016-01-01",
                       credibility=1.0, similarity=0.8)]
    weak = [Evidence(url="u", domain="blog.xyz", credibility=0.2, similarity=0.9)]

    v, c, _ = apply_guard("OUT_OF_CONTEXT", 0.9, [], None)
    assert v == "INSUFFICIENT_EVIDENCE", "no evidence must force not-sure"

    v, c, _ = apply_guard("OUT_OF_CONTEXT", 0.9, weak, None)
    assert v == "INSUFFICIENT_EVIDENCE", "untrusted-only evidence must force not-sure"

    v, c, _ = apply_guard("OUT_OF_CONTEXT", 0.2, strong, strong[0])
    assert v == "INSUFFICIENT_EVIDENCE", "low confidence must force not-sure"

    v, c, _ = apply_guard("OUT_OF_CONTEXT", 0.85, strong, strong[0])
    assert v == "OUT_OF_CONTEXT", "good evidence + confidence must pass through"

    # the guard must never make an answer stronger
    v, c, _ = apply_guard("INSUFFICIENT_EVIDENCE", 0.95, strong, strong[0])
    assert v == "INSUFFICIENT_EVIDENCE", "guard must never upgrade a verdict"


check("guard only ever becomes more cautious", _guard)


print()
if fails:
    print(f"{len(fails)} FAILED: {', '.join(fails)}")
    sys.exit(1)
print("all checks passed")

def _crop_guards():
    """crop_to_photo must keep the original whenever the box looks wrong.

    Qwen returns these coordinates as free text, so they can be hallucinated,
    inverted or nonsense. Cropping on a bad box means reverse-searching the
    wrong picture, which is worse than not cropping at all - so every doubtful
    case falls back to the full image.
    """
    import io
    from PIL import Image
    from app.vision import crop_to_photo

    im = Image.new("RGB", (800, 600), (30, 30, 30))
    for x in range(0, 800, 3):
        for y in range(0, 400, 3):
            im.putpixel((x, y), ((x * 7) % 256, (y * 11) % 256, 90))
    buf = io.BytesIO(); im.save(buf, "PNG")
    shot = buf.getvalue()

    bad = {
        "None":        None,
        "short":       [0.1, 0.2],
        "non-numeric": ["a", "b", "c", "d"],
        "inverted":    [0.8, 0.1, 0.2, 0.9],
        "out of range":[-0.1, 0.0, 1.2, 1.0],
        "too narrow":  [0.40, 0.0, 0.50, 1.0],
        "too short":   [0.0, 0.40, 1.0, 0.50],
        "96% of frame":[0.0, 0.0, 0.99, 0.97],
    }
    for why, box in bad.items():
        assert crop_to_photo(shot, box) is shot, f"{why}: should not have cropped"

    out = crop_to_photo(shot, [0.0, 0.0, 1.0, 0.666])
    assert out is not shot, "a sane box should crop"
    w, h = Image.open(io.BytesIO(out)).size
    assert w == 800 and 390 <= h <= 405, f"cropped to {w}x{h}, expected ~800x400"

    assert crop_to_photo(b"not an image", [0, 0, 1, 0.6]) == b"not an image", \
        "unreadable bytes must come back untouched, not raise"


check("crop_to_photo refuses implausible boxes", _crop_guards)


def _portrait_guard():
    """A library portrait must not be called out-of-context just for being old.

    Regression test for a real false positive: an NDTV story about Hafiz Saeed
    used a 2012 BBC portrait, and the pipeline called the story recycled. The
    photo really was from 2012 - but "older than the event" only means
    recycling for a picture OF the event. A face stays the same face.
    """
    from app.pipeline import apply_guard
    from app.schemas import Evidence, ImageRead

    old = Evidence(title="Hafiz Saeed: Pakistan's $10m bounty man", url="https://bbc.com/x",
                   domain="bbc.com", published="2012-04-04", credibility=0.95,
                   similarity=0.9)

    portrait = ImageRead(photo_kind="person_portrait", caption_text="declared fugitive")
    v, c, notes = apply_guard("OUT_OF_CONTEXT", 0.9, [old], old,
                              read=portrait, claim_support=3)
    assert v == "INSUFFICIENT_EVIDENCE", f"portrait still called {v}"
    assert c <= 0.45, f"confidence {c} should have been capped"
    assert any("portrait" in n for n in notes), "should say why"

    # an EVENT photo with the same evidence must still be flagged
    scene = ImageRead(photo_kind="event_scene", caption_text="flooding today")
    v2, c2, _ = apply_guard("OUT_OF_CONTEXT", 0.9, [old], old,
                            read=scene, claim_support=3)
    assert v2 == "OUT_OF_CONTEXT", f"event photo was wrongly spared: {v2}"
    assert c2 == 0.9, "event photo confidence should be untouched"

    # the guard may never make an answer MORE confident
    v3, c3, _ = apply_guard("IN_CONTEXT", 0.8, [old], old,
                            read=portrait, claim_support=0)
    assert v3 == "IN_CONTEXT" and c3 == 0.8, "guard must not touch IN_CONTEXT here"


check("guard spares portraits but not event photos", _portrait_guard)


def _orb_separates():
    """Same photograph vs different photograph, under crop + resize + re-encode.

    This replaced perceptual hashing for source verification. On a real case
    pHash gave distance 20 and 28 for pages carrying the SAME photo and 30 for
    one carrying a different photo - no threshold separates those, and the
    pipeline confidently called a genuine BBC photo recycled.

    ORB describes local corners and then RANSAC demands that the matches agree
    on one geometric transform. Two views of one photograph agree; two
    different photographs do not.
    """
    import io, random
    from PIL import Image, ImageDraw
    from app import imagematch

    if not imagematch.available():
        print("      (opencv not installed - skipped)")
        return

    def scene(seed):
        r = random.Random(seed)
        img = Image.new("RGB", (900, 600), (205, 205, 205))
        d = ImageDraw.Draw(img)
        for _ in range(140):
            x, y = r.randint(0, 880), r.randint(0, 580)
            c = (r.randint(0, 255), r.randint(0, 255), r.randint(0, 255))
            d.rectangle([x, y, x + r.randint(8, 60), y + r.randint(8, 60)], fill=c)
        # Place the figures differently per seed. An earlier version of this
        # test drew them at identical coordinates in both scenes, so the two
        # "different" images really did share geometry - ORB found 20
        # consistent inliers and was right to.
        for i in range(3):
            x = r.randint(40, 700)
            y = r.randint(120, 380)
            d.ellipse([x, y, x + 140, y + 160], fill=(222, 190, 160))
        return img

    def jpg(img, q=80):
        b = io.BytesIO(); img.convert("RGB").save(b, "JPEG", quality=q)
        return b.getvalue()

    base = scene(1)
    query = jpg(base.crop((40, 20, 870, 560)).resize((620, 404)), 85)

    same, detail = imagematch.compare(query, jpg(base.resize((300, 200)), 60))
    assert same is True, f"same photo rejected ({detail})"

    same, detail = imagematch.compare(
        query, jpg(base.crop((150, 80, 760, 520)).resize((400, 288)), 55))
    assert same is True, f"same photo, tighter crop, rejected ({detail})"

    same, detail = imagematch.compare(query, jpg(scene(2).resize((300, 200)), 60))
    assert same is False, f"different photo accepted ({detail})"

    # A flat logo has nothing to match on. "Cannot tell" must not become "no".
    same, _ = imagematch.compare(query, jpg(Image.new("RGB", (300, 200), "white")))
    assert same is None, "a featureless image must be undecidable, not a rejection"


check("ORB separates same photo from merely similar", _orb_separates)
