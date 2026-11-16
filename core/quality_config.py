# Laplacian variance measured on the fruit region (see core/quality.py).
# Provisional: sharp sample ~200, clearly blurry ~2. Tune on labelled photos.
MIN_BLUR_SCORE = 15.0

MIN_BRIGHTNESS = 30.0

MAX_BRIGHTNESS = 230.0


def check_quality(quality):
    blur_ok = quality["blur_score"] >= MIN_BLUR_SCORE

    brightness_ok = (
        MIN_BRIGHTNESS
        <= quality["brightness"]
        <= MAX_BRIGHTNESS
    )

    return {
        "blur_ok": blur_ok,
        "brightness_ok": brightness_ok,
        "quality_ok": blur_ok and brightness_ok,
    }