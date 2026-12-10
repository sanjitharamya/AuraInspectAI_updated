import os
from typing import Any

import cv2
import numpy as np

from core.schema import VisionResult, validate_crop
from core.quality import evaluate_image_quality
from core.quality_config import check_quality
from core.size_measurement import measure_tomato_dimensions_px
from vision.segmentation import segment_tomato_with_quality
from vision.guava_segmentation import segment_guava
from vision import defect_model


def calculate_defect_pct(image: np.ndarray, mask: np.ndarray) -> float:
    """
    Estimate visible defect percentage inside the fruit mask.

    v2 - fixes false defects on clean fruit:
      * the shaded rim and mask-edge pixels are not inspected
      * the green calyx / leaves / stem at the top of the fruit are not defects
      * specular glare is not a defect
      * "brown" is judged against the fruit's OWN colour, so orange or
        pale-red tomatoes are not marked defective
      * a colour change alone is not enough; it must also be dark/bright/odd
    The percentage is measured on the inspected surface (rim and calyx excluded).
    """

    if image is None or mask is None:
        return 0.0

    fruit = mask > 0
    fruit_pixels = int(np.count_nonzero(fruit))

    if fruit_pixels == 0:
        return 0.0

    def ellipse(size):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

    # ---------------------------------------------------------
    # 1. Colour spaces (OpenCV hue is 0-180; red wraps around 0)
    # ---------------------------------------------------------
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    h = hsv[:, :, 0].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)

    l = lab[:, :, 0].astype(np.float32)
    a = lab[:, :, 1].astype(np.float32)
    b = lab[:, :, 2].astype(np.float32)

    # Signed hue: red ~ 0, orange ~ +10, yellow ~ +25, green ~ +60
    hue = np.where(h > 90, h - 180.0, h)

    # ---------------------------------------------------------
    # 2. Area that is inspected: inside the fruit, away from the rim
    # ---------------------------------------------------------
    rim = max(5, int(0.03 * np.sqrt(fruit_pixels)))
    inner = (
        cv2.erode(fruit.astype(np.uint8) * 255, ellipse(2 * rim + 1)) > 0
    )
    if np.count_nonzero(inner) < 0.2 * fruit_pixels:
        inner = fruit.copy()

    ys, _xs = np.where(fruit)
    box_top = int(ys.min())
    box_height = int(ys.max()) - box_top + 1

    # The fruit's own typical colour (coloured pixels only, so glare is ignored)
    reference = inner & (s >= 60) & (v >= 40)
    if np.count_nonzero(reference) < 50:
        reference = inner
    median_hue = float(np.median(hue[reference]))
    median_v = float(np.median(v[reference]))

    # ---------------------------------------------------------
    # 3. Local appearance model (unchanged idea)
    # ---------------------------------------------------------
    fruit_weights = fruit.astype(np.float32)
    sigma = max(10.0, 0.06 * np.sqrt(fruit_pixels))  # scale with fruit size
    local_weight = cv2.GaussianBlur(fruit_weights, (0, 0), sigma)
    local_weight = np.maximum(local_weight, np.finfo(np.float32).eps)

    local_l = cv2.GaussianBlur(l * fruit_weights, (0, 0), sigma) / local_weight
    local_a = cv2.GaussianBlur(a * fruit_weights, (0, 0), sigma) / local_weight
    local_b = cv2.GaussianBlur(b * fruit_weights, (0, 0), sigma) / local_weight

    delta_l = np.abs(l - local_l)
    delta_chroma = np.sqrt((a - local_a) ** 2 + (b - local_b) ** 2)

    colour_anomaly = delta_chroma > 22.0
    # defects are DARKER than their surroundings; highlight edges are brighter
    brightness_anomaly = (local_l - l) > 28.0

    # ---------------------------------------------------------
    # 4. Explicit abnormalities
    # ---------------------------------------------------------
    # green = clearly shifted away from THIS fruit's own colour, so a green
    # (unripe) or yellow tomato is not all "green defect"
    green_region = (
        (h >= 30) & (h <= 95) & (s >= 45) & (v <= 220)
        & ((hue - median_hue) >= 20.0)
    )

    # brown = darker than the fruit AND hue shifted toward orange/brown
    # relative to this fruit's own colour (not a fixed hue range)
    brown_region = (
        (hue - median_hue >= 5.0) &
        (s >= 55) &
        (v <= 0.85 * median_v)
    )

    dark_region = (
        ((v < 65) | (v < 0.5 * median_v))
        & ((delta_l > 18.0) | (delta_chroma > 15.0))
    )

    # pale / white mould: low saturation, bright AND TEXTURED.
    # Shiny highlights are equally pale but perfectly smooth (local std ~3),
    # mould / fungus / exposed flesh is rough (local std 11-16).
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_mean = cv2.blur(gray, (7, 7))
    g_std = np.sqrt(np.maximum(cv2.blur(gray * gray, (7, 7)) - g_mean * g_mean, 0))
    texture = cv2.blur(g_std, (21, 21))
    pale_region = (s < 55) & (v >= 75) & (delta_chroma > 8) & (texture > 7.0)

    explicit_abnormality = green_region | brown_region | dark_region | pale_region

    # ---------------------------------------------------------
    # 5. Things that are NOT defects
    # ---------------------------------------------------------
    # Calyx: green parts in the top part of the fruit, plus a margin that
    # covers the stem and leaf shadows.
    top_zone = np.zeros(fruit.shape, dtype=bool)
    top_zone[box_top: box_top + int(0.35 * box_height), :] = True
    calyx = cv2.dilate(
        (green_region & fruit & top_zone).astype(np.uint8) * 255,
        ellipse(25),
    ) > 0

    # Specular glare (bright and nearly white) plus its soft halo
    # Only SMALL bright blobs are glare. Large bright low-saturation patches
    # are mould / rot and must stay as defects.
    bright = ((v >= 225) & (s < 90) & fruit).astype(np.uint8) * 255
    n_g, lab_g, st_g, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    glare_core = np.zeros(fruit.shape, np.uint8)
    for gi in range(1, n_g):
        area_g = st_g[gi, cv2.CC_STAT_AREA]
        if area_g < 4:
            continue
        blob = (lab_g == gi).astype(np.uint8)
        cnt_g, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull_area = cv2.contourArea(cv2.convexHull(cnt_g[0])) if cnt_g else 0.0
        solidity = area_g / hull_area if hull_area > 0 else 0.0
        # glare: compact, smooth, small. mould: big and/or ragged.
        if area_g < 0.05 * fruit_pixels and solidity >= 0.85:
            glare_core[lab_g == gi] = 255
    glare = cv2.dilate(glare_core, ellipse(7)) > 0

    # ---------------------------------------------------------
    # 6. Combine evidence
    # ---------------------------------------------------------
    candidate = explicit_abnormality | (colour_anomaly & brightness_anomaly)
    candidate &= inner
    candidate &= ~calyx
    candidate &= ~glare

    # ---------------------------------------------------------
    # 7. Morphological cleanup
    # ---------------------------------------------------------
    kernel_small = ellipse(5)

    candidate = cv2.morphologyEx(
        candidate.astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel_small
    )
    candidate[~inner] = 0

    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel_small)
    candidate[~inner] = 0

    # ---------------------------------------------------------
    # 8. Remove tiny regions and small dark bits next to the stem
    # ---------------------------------------------------------
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate, connectivity=8
    )

    cleaned = np.zeros_like(candidate)
    min_component_area = max(150, int(fruit_pixels * 0.0015))
    stem_band_bottom = box_top + int(0.22 * box_height)

    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_component_area:
            continue

        comp_top = stats[label, cv2.CC_STAT_TOP]
        comp_bottom = comp_top + stats[label, cv2.CC_STAT_HEIGHT]
        if comp_bottom <= stem_band_bottom and area < 0.04 * fruit_pixels:
            continue  # dried calyx / stem, not fruit damage

        cleaned[labels == label] = 255

    # ---------------------------------------------------------
    # 9. Defect percentage of the inspected surface
    # ---------------------------------------------------------
    inspected = inner & ~calyx
    inspected_pixels = int(np.count_nonzero(inspected))
    if inspected_pixels == 0:
        return 0.0

    defect_pixels = int(np.count_nonzero((cleaned > 0) & inspected))
    return float(100.0 * defect_pixels / inspected_pixels)

def _defect_limit() -> float:
    """The single defect limit (%) from config/config.yaml."""
    try:
        from core.routing import _load_config

        return float(_load_config()["routing"]["thresholds"]["defect_low_pct"])
    except Exception:
        return 5.0


def assess_defect(image: np.ndarray, mask: np.ndarray) -> "tuple[float, bool]":
    """
    Returns (defect_pct, needs_review).

    Two independent methods are used:
      * the trained U-Net (vision/defect_model.py)  -> the reported defect %
      * the old colour heuristic (calculate_defect_pct) -> a cross-check

    If they fall on different sides of the defect limit (for example the
    model says 11% but the colour method says 1%), the result is NOT trusted
    automatically: needs_review=True sends the fruit to a person instead of
    silently putting it into Bin 1 or Bin 4.

    If the model is unavailable or fails, the heuristic is used alone.
    """
    heuristic = calculate_defect_pct(image, mask)

    if not defect_model.is_available():
        return heuristic, False

    try:
        model_pct = defect_model.calculate_defect_pct_model(image, mask)
    except Exception as exc:  # never let a model problem break inspection
        print(f"[AuraInspect] defect model failed, using heuristic: {exc}")
        return heuristic, False

    limit = _defect_limit()
    disagree = (model_pct > limit) != (heuristic > limit)

    # Clearly bad fruit goes straight to Bin 4: when the U-Net is far above
    # the limit, the weaker colour method disagreeing is not a reason to ask
    # a person. Only fruit close to the limit is reviewed.
    # Set AURA_DEFECT_REJECT_BAND=0 to disable (always review disagreements).
    reject_band = float(os.environ.get("AURA_DEFECT_REJECT_BAND", "5"))
    if reject_band > 0 and model_pct >= limit + reject_band:
        disagree = False

    return float(model_pct), bool(disagree)


def inspect_image(image: Any, crop: str) -> VisionResult:
    """
    Shared inspection interface.

    Accepts either an OpenCV/NumPy image array or an image path.
    """
    validate_crop(crop)

    if isinstance(image, (str, bytes)):
        loaded_image = cv2.imread(str(image))

        if loaded_image is None:
            return VisionResult(
                fruit_found=False,
                crop=crop,
                review_reasons=["image_quality"],
                segmentation_quality="invalid_image",
            )

        return inspect_array(loaded_image, crop)

    return inspect_array(image, crop)


def inspect_array(image: Any, crop: str) -> VisionResult:
    """
    Run image quality and tomato segmentation inspection.
    """
    validate_crop(crop)

    if image is None:
        return VisionResult(
            fruit_found=False,
            crop=crop,
            review_reasons=["image_quality"],
            segmentation_quality="invalid_image",
        )

    quality = evaluate_image_quality(image)
    quality_status = check_quality(quality)

    review_reasons = []

    if not quality_status["quality_ok"]:
        review_reasons.append("image_quality")

    if crop == "guava":
        mask, overlay, fruit_found, _mask_area_ratio, seg_quality = segment_guava(image)

        if not fruit_found:
            review_reasons.append("segmentation_failure")

        return VisionResult(
            fruit_found=fruit_found,
            crop=crop,
            segmentation_quality=seg_quality,
            mask=mask,
            overlay=overlay,
            blur_value=quality["blur_score"],
            brightness_value=quality["brightness"],
            review_reasons=review_reasons,
        )

    (
        mask,
        overlay,
        fruit_found,
        _mask_area_ratio,
        segmentation_quality,
    ) = segment_tomato_with_quality(image)

    if not fruit_found:
        review_reasons.append("segmentation_failure")

    defect_pct = None
    calibration_valid = False
    width_mm = None
    length_mm = None
    size_mm = None
    width_px = None
    length_px = None

    if fruit_found:
        defect_pct, defect_disagreement = assess_defect(image, mask)
        if defect_disagreement:
            # model and colour method disagree about the defect limit:
            # a person decides (routes to the review bin, AI suggestion kept)
            review_reasons.append("defect_boundary")
        width_px, length_px = measure_tomato_dimensions_px(mask)
        review_reasons.append("calibration_invalid")

    return VisionResult(
        fruit_found=fruit_found,
        crop=crop,
        defect_pct=defect_pct,
        calibration_valid=calibration_valid,
        width_px=width_px,
        length_px=length_px,
        width_mm=width_mm,
        length_mm=length_mm,
        size_mm=size_mm,

        segmentation_quality=segmentation_quality,
        blur_value=quality["blur_score"],
        brightness_value=quality["brightness"],
        review_reasons=review_reasons,
        mask=mask,
        overlay=overlay,
    )