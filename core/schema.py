from dataclasses import dataclass, field
from typing import Any, Optional


# ============================================================
# Fixed project values
# ============================================================

CROPS = ("tomato", "guava")

BIN_IDS = (1, 2, 3, 4)

BIN_MEANINGS = {
    1: "High-quality large fruit",
    2: "High-quality medium fruit",
    3: "Review bin / uncertain fruit, a person decides",
    4: "Visible defect above 5% / reject",
}

REVIEW_REASONS = (
    "image_quality",
    "segmentation_failure",
    "segmentation_uncertain",
    "calibration_invalid",
    "defect_boundary",
    "size_boundary",
    "below_minimum_size",
)

REVIEW_STATUSES = (
    "not_required",
    "review_pending",
    "reviewed",
)

DATASET_SPLITS = (
    "DEVELOPMENT",
    "MARGIN",
    "HELD_OUT",
)


# ============================================================
# Vision result returned by inspect_image(image, crop)
# ============================================================

@dataclass
class VisionResult:
    fruit_found: bool
    crop: str

    # Defect measurements
    defect_pct: Optional[float] = None

    # Pixel measurements
    width_px: Optional[float] = None
    length_px: Optional[float] = None

    # Calibrated measurements
    width_mm: Optional[float] = None
    length_mm: Optional[float] = None
    size_mm: Optional[float] = None

    # Calibration and image quality
    calibration_valid: bool = False
    segmentation_quality: Optional[str] = None
    blur_value: Optional[float] = None
    brightness_value: Optional[float] = None

    # Reasons generated during vision processing
    review_reasons: list[str] = field(default_factory=list)

    # In-memory visual outputs
    mask: Any = None
    overlay: Any = None


# ============================================================
# Final decision record
# ============================================================

@dataclass
class Decision:
    # AI result must remain separate from human decision
    ai_suggested_bin: Optional[int] = None
    auto_accepted: bool = False
    human_bin: Optional[int] = None
    final_bin: Optional[int] = None

    # Review information
    review_status: str = "not_required"
    review_reasons: list[str] = field(default_factory=list)

    # Reviewer information
    reviewer_name: Optional[str] = None
    review_timestamp: Optional[str] = None

    # Retake / review outcome
    retake_requested: bool = False
    retake_reason: Optional[str] = None
    review_outcome: Optional[str] = None

    # Configuration used for the decision
    config_version: Optional[str] = None


# ============================================================
# Validation helpers
# ============================================================

def validate_crop(crop: str) -> None:
    if crop not in CROPS:
        raise ValueError(
            f"Invalid crop '{crop}'. Expected one of: {CROPS}"
        )


def validate_bin(bin_id: Optional[int]) -> None:
    if bin_id is None:
        return

    if bin_id not in BIN_IDS:
        raise ValueError(
            f"Invalid bin '{bin_id}'. Expected one of: {BIN_IDS}"
        )


def validate_review_reasons(
    reasons: list[str] | None,
) -> None:
    if reasons is None:
        return

    invalid = set(reasons) - set(REVIEW_REASONS)

    if invalid:
        raise ValueError(
            f"Invalid review reason(s): {sorted(invalid)}"
        )


def validate_review_status(status: str) -> None:
    if status not in REVIEW_STATUSES:
        raise ValueError(
            f"Invalid review status '{status}'. "
            f"Expected one of: {REVIEW_STATUSES}"
        )


def validate_split(split: str) -> None:
    if split not in DATASET_SPLITS:
        raise ValueError(
            f"Invalid split '{split}'. "
            f"Expected one of: {DATASET_SPLITS}"
        )