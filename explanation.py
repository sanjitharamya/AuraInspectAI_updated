"""Plain-language explanation of why a tomato was routed (or not routed) to a bin.

Pure Python (no FastAPI import) so it can be unit-tested on its own.
Used by api.py -> returned as `explanation` in the /api/inspect response.
"""
from __future__ import annotations

REVIEW_TEXT = {
    "image_quality": "The photo is too blurry or too dark/bright to trust.",
    "segmentation_failure": "The fruit could not be outlined reliably (missing, cut off by the photo edge, or an odd size).",
    "segmentation_uncertain": "The outline or measurements are not validated yet.",
    "calibration_invalid": "Size could not be measured because no valid mm-per-pixel scale was given.",
    "size_boundary": "Size cut-offs for this crop are not configured.",
    "below_minimum_size": "The fruit is smaller than the minimum size for Bin 2.",
}


def _bin_name(config: dict, n: int) -> str:
    return str((config.get("bins") or {}).get(n, f"Bin {n}"))


def explain_decision(vr, decision, config: dict) -> dict:
    """Return {"headline": str, "points": [str, ...], "bin": int | None}."""
    t = config["routing"]["thresholds"]
    limit = float(t["defect_low_pct"])
    margin = float(config.get("review_margins", {}).get("initial_placeholder_points", 1))
    sizes = (config.get("size_thresholds") or {}).get(vr.crop) or {}
    large_min, medium_min = sizes.get("large_min_mm"), sizes.get("medium_min_mm")

    d = vr.defect_pct
    size = vr.size_mm
    suggested = decision.ai_suggested_bin
    pending = decision.review_status == "review_pending"
    points: list[str] = []

    # ---- nothing measurable -------------------------------------------------
    if not vr.fruit_found or d is None:
        points.append("No fruit could be outlined reliably, so there is nothing to measure.")
        for code in decision.review_reasons:
            if code in REVIEW_TEXT:
                points.append(REVIEW_TEXT[code])
        points.append("This fruit goes to Bin 3 (review bin). A person must look at it and choose Bin 1, 2 or 4.")
        return {"headline": "Bin 3 · Review bin: sent to human review", "points": points, "bin": None}

    # ---- the rule that produced the suggestion ------------------------------
    points.append(
        f"Defect area is {d:.1f}% of the visible fruit surface (edge rim and green stem/calyx are not counted)."
    )
    if d > limit:
        points.append(f"{d:.1f}% is above the {limit:g}% limit, so this is a visible defect: Bin 4 (reject routing).")
        points.append("Defect is checked first, so the fruit's size does not matter for Bin 4.")
    else:
        points.append(f"{d:.1f}% is at or below {limit:g}%, so this is a low-defect fruit and it is graded by size.")
        if size is None:
            points.append("Size could not be measured (enter the mm-per-pixel scale), so Bin 1 vs Bin 2 cannot be decided.")
        elif large_min is not None and medium_min is not None:
            if size >= float(large_min):
                points.append(f"Size is {size:.0f} mm, which is at least {float(large_min):g} mm: Bin 1 (large).")
            elif size >= float(medium_min):
                points.append(
                    f"Size is {size:.0f} mm: at least {float(medium_min):g} mm but under {float(large_min):g} mm: Bin 2 (medium)."
                )
            else:
                points.append(f"Size is {size:.0f} mm, under the {float(medium_min):g} mm minimum, so no automatic bin applies.")

    # ---- why a person must confirm (if they must) --------------------------
    if pending:
        for code in decision.review_reasons:
            if code == "defect_boundary":
                points.append(
                    f"Defect {d:.1f}% is within {margin:g} point(s) of the {limit:g}% limit. "
                    "A small measurement error could move it to a different bin, so a person confirms."
                )
            elif code == "calibration_invalid" and size is None:
                continue  # already explained in the size step above
            elif code == "image_quality":
                from core.quality_config import MAX_BRIGHTNESS, MIN_BLUR_SCORE, MIN_BRIGHTNESS
                points.append(
                    f"{REVIEW_TEXT[code]} (sharpness {vr.blur_value:.0f}, needs at least {MIN_BLUR_SCORE:g}; "
                    f"brightness {vr.brightness_value:.0f}, needs {MIN_BRIGHTNESS:g} to {MAX_BRIGHTNESS:g})"
                    if vr.blur_value is not None and vr.brightness_value is not None else REVIEW_TEXT[code]
                )
            elif code in REVIEW_TEXT:
                points.append(REVIEW_TEXT[code])
        if suggested:
            points.append(f"The AI suggestion (Bin {suggested}) is kept in the record. The fruit waits in Bin 3 (review bin) until a person chooses its final bin.")
            headline = f"Bin 3 · Review bin (AI suggests Bin {suggested})"
        else:
            points.append("No automatic bin could be suggested. The fruit is in Bin 3 (review bin) and in the Review queue.")
            headline = "Bin 3 · Review bin: sent to human review"
    else:
        points.append("Image quality, outline and measurements all passed and the defect is not near a limit, so the bin was accepted automatically.")
        headline = f"Bin {suggested} · {_bin_name(config, suggested)}"

    return {"headline": headline, "points": points, "bin": suggested}