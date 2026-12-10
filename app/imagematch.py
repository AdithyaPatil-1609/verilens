"""Is this the same photograph, or just a similar one?

This is the hardest question in the project and the one that produced its
worst failure. Google Lens returns "visual matches", which includes different
photographs of the same subject - a different picture of the same politician,
taken two months earlier. Treating one of those as the origin made VeriLens
announce, at 100% confidence, that a genuine BBC photograph published that
morning had been recycled.

Why the obvious approach does not work
--------------------------------------
A 64-bit DCT perceptual hash compares two images by downscaling both to 32x32
and keeping the low-frequency corner. That is robust to resizing and
re-compression, which is why it is right for the provenance graph, where we
compare a forwarded copy against the original.

It is NOT robust to cropping. Here the two sides are a crop of a screenshot
and a Google thumbnail, which differ in framing, aspect ratio and encoding.
Measured on a real case:

    apnews.com   same photo       distance 28
    bbc.com      same photo       distance 20
    dw.com       DIFFERENT photo  distance 30

Random unrelated images average 32. True matches at 20-28 against a true
non-match at 30 leaves no threshold that separates them - the signal is barely
above noise. No amount of tuning fixes that; the measure is wrong for the job.

What works instead
------------------
Local feature matching. ORB finds a few hundred distinctive corners in each
image and describes the pixels around them. Those descriptors survive
cropping, scaling and re-encoding, because a corner is still a corner when you
cut away half the picture.

Matching descriptors alone is not enough - two photographs of the same room
share plenty of corners. So matches are then checked geometrically: RANSAC
looks for a single homography that maps one set of points onto the other. Two
views of the same photograph agree on one consistent transform and produce
many inliers. Two different photographs produce scattered matches that no
single transform explains, and almost no inliers.

That geometric step is what separates "looks similar" from "is the same".
"""

from typing import Optional, Tuple

# Decision threshold on geometrically consistent matches. Different photos of
# the same subject land in the low single digits; the same photograph, even
# cropped and re-encoded, typically gives dozens.
# Two conditions, because either alone is foolable.
#
# MIN_INLIERS: enough geometrically consistent points to mean anything.
# MIN_INLIER_FRACTION: of the matches that survived the ratio test, how many
# agree on ONE transform. Two photographs of the same scene share incidental
# structure - a doorway, a row of chairs - and can rack up a respectable
# inlier count while most matches disagree. The same photograph produces
# near-total agreement. The fraction is what tells those apart, and it is why
# counting alone let a different photo through at 20 inliers.
MIN_INLIERS = 18

# Fewer raw correspondences than this and neither answer is supportable - a
# featureless thumbnail of a face can produce a handful of matches that agree
# by luck. Below it we return None ("could not tell") rather than False.
MIN_MATCHES_TO_JUDGE = 25
MIN_INLIER_FRACTION = 0.55
RATIO = 0.75          # Lowe's ratio test
WORK_SIZE = 480       # longest side; bigger is slower, not notably better


def _decode(data: bytes):
    import cv2
    import numpy as np

    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > WORK_SIZE:
        s = WORK_SIZE / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def available() -> bool:
    try:
        import cv2  # noqa: F401
        return True
    except ImportError:
        return False


def compare(query: bytes, candidate: bytes) -> Tuple[Optional[bool], str]:
    """Return (same_photo, human-readable detail).

    (None, reason) means we could not tell - which is different from "no", and
    the caller must treat it that way. Refusing to decide is safe; deciding
    wrongly is what broke the pipeline in the first place.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None, "opencv not installed"

    a, b = _decode(query), _decode(candidate)
    if a is None or b is None:
        return None, "could not decode"

    orb = cv2.ORB_create(nfeatures=1200, scaleFactor=1.2, nlevels=8)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)

    if da is None or db is None or len(ka) < 12 or len(kb) < 12:
        # Flat images - a logo, a plain banner - have nothing to match on.
        return None, "too few features"

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    try:
        pairs = bf.knnMatch(da, db, k=2)
    except cv2.error:
        return None, "matcher failed"

    good = [m for m, n in (p for p in pairs if len(p) == 2)
            if m.distance < RATIO * n.distance]

    if len(good) < 8:
        return False, f"{len(good)} raw matches"

    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    try:
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    except cv2.error:
        return None, "homography failed"

    inliers = int(mask.sum()) if mask is not None else 0
    frac = inliers / len(good)
    detail = f"{inliers}/{len(good)} inliers ({frac:.0%} agree)"

    # Not enough correspondences to have an opinion.
    #
    # A Hindustan Times thumbnail gave 9 inliers out of 11 matches - 82%
    # agreement, which in the validation run was squarely in same-photo
    # territory (84-89%, against 29-39% for different photos). It was called
    # "different photo" purely because 9 is below MIN_INLIERS, and that answer
    # then fed "every checked page had a DIFFERENT photo".
    #
    # With eleven points in total neither answer is supportable. Saying so
    # costs us a page of evidence; saying "different" costs us a correct
    # verdict, and claims something we did not establish.
    if len(good) < MIN_MATCHES_TO_JUDGE and not (
            inliers >= MIN_INLIERS and frac >= MIN_INLIER_FRACTION):
        return None, detail + " - too few points to judge"

    same = inliers >= MIN_INLIERS and frac >= MIN_INLIER_FRACTION
    return same, detail


def compare_or_hash(query: bytes, candidate: bytes,
                    query_phash: str = "", hash_bits: int = 12
                    ) -> Tuple[Optional[bool], str]:
    """ORB when OpenCV is available, perceptual hash when it is not.

    The hash path is kept only so the app still runs on a machine without
    OpenCV. It is the measure this module exists to replace, so when it is
    used the detail string says so and the caller should not lean on it.
    """
    if available():
        return compare(query, candidate)

    if not query_phash:
        return None, "no comparison available"
    try:
        from .graph import hamming, phash
        d = hamming(phash(candidate), query_phash)
        return d <= hash_bits, f"phash d={d} (opencv missing)"
    except Exception:                            # noqa: BLE001
        return None, "comparison failed"
