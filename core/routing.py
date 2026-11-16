import math
from pathlib import Path

import yaml

from core.schema import (
    Decision,
    VisionResult,
    validate_crop,
    validate_bin,
    validate_review_reasons,
    validate_review_status,
)


CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.yaml"


def _load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if not isinstance(config, dict):
        raise ValueError("Project configuration must be a YAML mapping.")

    return config


def _pending_review(
    decision: Decision,
    reasons: list[str],
) -> Decision:
    decision.auto_accepted = False
    decision.final_bin = None
    decision.review_status = "review_pending"
    decision.review_reasons = list(dict.fromkeys(reasons))

    validate_review_reasons(decision.review_reasons)
    validate_review_status(decision.review_status)
    validate_bin(decision.ai_suggested_bin)
    return decision


def route(vision_result: VisionResult) -> Decision:
    """
    Apply defect-first routing.

    Bin 4: visible defect above the single defect limit (reject routing).
    Bins 1 and 2: low-defect fruit only, after size boundaries
    and valid size calibration are available.
    Bin 3: the review bin. Uncertain fruit stays pending (final bin empty)
    until a person chooses Bin 1, 2 or 4.
    """

    validate_crop(vision_result.crop)
    config = _load_config()
    routing = config.get("routing", {})
    thresholds = routing.get("thresholds", {})

    defect_limit = float(thresholds["defect_low_pct"])

    if not (math.isfinite(defect_limit) and 0 <= defect_limit <= 100):
        raise ValueError("Defect limit must satisfy 0 <= limit <= 100.")

    decision = Decision(
        config_version=config.get("project", {}).get("config_version")
    )

    allowed_reasons = {
        "image_quality",
        "segmentation_failure",
        "segmentation_uncertain",
        "calibration_invalid",
        "defect_boundary",
        "size_boundary",
        "below_minimum_size",
    }
    reasons = [
        reason
        for reason in vision_result.review_reasons
        if reason in allowed_reasons
    ]

    if not vision_result.fruit_found:
        if not reasons:
            reasons.append("segmentation_failure")
        return _pending_review(decision, reasons)

    if vision_result.segmentation_quality != "PASS":
        if "segmentation_uncertain" not in reasons:
            reasons.append("segmentation_uncertain")
        return _pending_review(decision, reasons)

    defect_pct = vision_result.defect_pct
    if (
        defect_pct is None
        or not math.isfinite(float(defect_pct))
        or not 0 <= float(defect_pct) <= 100
    ):
        if "segmentation_failure" not in reasons:
            reasons.append("segmentation_failure")
        return _pending_review(decision, reasons)

    defect_pct = float(defect_pct)

    # The configured 3-percentage-point margin is provisional.
    margin = float(
        config.get("review_margins", {}).get("initial_placeholder_points", 3)
    )

    near_limit = abs(defect_pct - defect_limit) <= margin

    # Defect-first: size is irrelevant for Bin 4.
    if defect_pct > defect_limit:
        decision.ai_suggested_bin = 4

    else:
        # Low-defect fruit requires valid size calibration and configured
        # crop-specific boundaries before Bin 1 or Bin 2 can be assigned.
        if not vision_result.calibration_valid:
            reasons.append("calibration_invalid")
            return _pending_review(decision, reasons)

        size = vision_result.size_mm
        if size is None or not math.isfinite(float(size)) or float(size) <= 0:
            reasons.append("calibration_invalid")
            return _pending_review(decision, reasons)

        size_rules = config.get("size_thresholds", {}).get(vision_result.crop)
        if not isinstance(size_rules, dict):
            # Size cutoffs have not yet been defined in the project config.
            reasons.append("size_boundary")
            return _pending_review(decision, reasons)

        large_min = size_rules.get("large_min_mm")
        medium_min = size_rules.get("medium_min_mm")

        if large_min is None or medium_min is None:
            reasons.append("size_boundary")
            return _pending_review(decision, reasons)

        large_min = float(large_min)
        medium_min = float(medium_min)

        if not (
            math.isfinite(large_min)
            and math.isfinite(medium_min)
            and 0 < medium_min < large_min
        ):
            raise ValueError(
                f"Invalid size thresholds for crop '{vision_result.crop}'."
            )

        if float(size) >= large_min:
            decision.ai_suggested_bin = 1

        elif float(size) >= medium_min:
            decision.ai_suggested_bin = 2

        else:
            reasons.append("below_minimum_size")
            return _pending_review(decision, reasons)

    if near_limit:
        reasons.append("defect_boundary")

    if reasons:
        return _pending_review(decision, reasons)

    decision.auto_accepted = True
    decision.final_bin = decision.ai_suggested_bin
    decision.review_status = "not_required"

    validate_bin(decision.ai_suggested_bin)
    validate_bin(decision.final_bin)
    validate_review_status(decision.review_status)
    return decision
