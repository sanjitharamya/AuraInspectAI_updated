import cv2
import numpy as np
from typing import Tuple, Optional


# ============================================================
# 1. ESTIMATE BACKGROUND COLOR
# ============================================================

def estimate_background_color(
    image: np.ndarray,
    border_ratio: float = 0.05
) -> np.ndarray:
    """
    Estimate the background color from the image borders.

    The controlled setup uses a matte background, so the outer
    border of the image should mainly contain background pixels.

    Returns:
        Median LAB background color.
    """

    if image is None:
        raise ValueError("Input image is None.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "Input image must be a BGR color image."
        )

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    height, width = lab.shape[:2]

    border = max(
        1,
        int(min(height, width) * border_ratio)
    )

    # Extract pixels from all four borders
    top = lab[:border, :, :]
    bottom = lab[height - border:, :, :]
    left = lab[:, :border, :]
    right = lab[:, width - border:, :]

    border_pixels = np.concatenate(
        [
            top.reshape(-1, 3),
            bottom.reshape(-1, 3),
            left.reshape(-1, 3),
            right.reshape(-1, 3),
        ],
        axis=0
    )

    # Median is resistant to small noise and outliers
    background_color = np.median(
        border_pixels,
        axis=0
    )

    return background_color.astype(np.float32)


# ============================================================
# 2. CREATE BACKGROUND MASK
# ============================================================

def create_background_mask(
    image: np.ndarray,
    background_color: np.ndarray,
    threshold: float = 18.0
) -> np.ndarray:
    """
    Separate foreground from the background using LAB distance.

    White (255) = possible foreground
    Black (0)   = background
    """

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    )

    lab_float = lab.astype(np.float32)
    difference = np.linalg.norm(
        lab_float - background_color,
        axis=2
    )
    chroma_difference = np.linalg.norm(
        lab_float[:, :, 1:] - background_color[1:],
        axis=2
    )

    mask = np.zeros(
        difference.shape,
        dtype=np.uint8
    )
    mask[(difference > threshold) & (chroma_difference > threshold)] = 255

    return mask


# ============================================================
# 2b. REMOVE FULL-WIDTH BANDS (watermark banners, frame edges)
# ============================================================

def remove_edge_bands(mask: np.ndarray, band_fraction: float = 0.85) -> np.ndarray:
    """
    Zero out rows/columns that are foreground almost across the whole image.
    A fruit never spans 85% of the image width, but a watermark banner,
    a table edge or a scanner border does. Without this, the banner merges
    with the fruit and the whole contour is rejected.
    """
    result = mask.copy()
    fg = result > 0
    h, w = fg.shape
    edge_h, edge_w = int(0.2 * h), int(0.2 * w)   # banners live at the edges only
    rows = fg.mean(axis=1) >= band_fraction
    cols = fg.mean(axis=0) >= band_fraction
    rows[edge_h: h - edge_h] = False
    cols[edge_w: w - edge_w] = False
    result[rows, :] = 0
    result[:, cols] = 0
    return result


# ============================================================
# 3. CLEAN MASK
# ============================================================

def clean_mask(
    mask: np.ndarray,
    kernel_size: int = 7
) -> np.ndarray:
    """
    Clean the segmentation mask using morphological operations.

    Opening:
        Removes small isolated noise.

    Closing:
        Fills small holes and connects small gaps.
    """

    if kernel_size < 1:
        kernel_size = 1

    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    # Remove small noise
    cleaned = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # Fill small holes and gaps
    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_CLOSE,
        kernel
    )

    return cleaned


# ============================================================
# 4. FIND LARGEST VALID CONTOUR
# ============================================================

def _border_contact_fraction(contour, shape) -> float:
    """Length of the contour lying on the image frame / total contour length."""
    h, w = shape[:2]
    blank = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(blank, [contour], -1, 255, cv2.FILLED)
    on_frame = (
        int(np.count_nonzero(blank[0, :])) + int(np.count_nonzero(blank[-1, :]))
        + int(np.count_nonzero(blank[:, 0])) + int(np.count_nonzero(blank[:, -1]))
    )
    perimeter = cv2.arcLength(contour, True)
    return float(on_frame / perimeter) if perimeter > 0 else 1.0


def find_largest_valid_contour(
    mask: np.ndarray,
    min_area_ratio: float = 0.01,
    max_area_ratio: float = 0.90,
    max_border_contact: float = 0.18,
) -> Optional[np.ndarray]:
    """
    Pick the most fruit-like contour.

    * area must be between min/max ratio
    * a small touch of the frame (stem tip, shadow) is tolerated; a fruit
      that is really cut off (>18% of its outline on the frame) is rejected
    * score = area, weighted down the further the blob is from the centre
    """
    height, width = mask.shape[:2]
    image_area = height * width
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best, best_score = None, -1.0
    for contour in contours:
        area = cv2.contourArea(contour)
        ratio = area / image_area
        if ratio < min_area_ratio or ratio > max_area_ratio:
            continue
        if _border_contact_fraction(contour, mask.shape) > max_border_contact:
            continue
        m = cv2.moments(contour)
        if m["m00"] <= 0:
            continue
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        dist = np.hypot((cx - width / 2) / width, (cy - height / 2) / height)
        score = area * (1.0 - min(dist, 0.9))
        if score > best_score:
            best, best_score = contour, score
    return best


# ============================================================
# 5. REMOVE REFERENCE OBJECT
# ============================================================

def remove_reference_region(
    mask: np.ndarray,
    reference_roi: Optional[
        Tuple[int, int, int, int]
    ] = None
) -> np.ndarray:
    """
    Remove the calibration/reference object from the mask.

    reference_roi format:

        (x, y, width, height)

    If reference_roi is None, nothing is removed.
    """

    if reference_roi is None:
        return mask.copy()

    x, y, width, height = reference_roi

    result = mask.copy()

    image_height, image_width = result.shape

    x1 = max(0, x)
    y1 = max(0, y)

    x2 = min(
        image_width,
        x + width
    )

    y2 = min(
        image_height,
        y + height
    )

    result[y1:y2, x1:x2] = 0

    return result


# ============================================================
# 6. CREATE FINAL TOMATO MASK
# ============================================================

def _foreground_evidence(image: np.ndarray) -> np.ndarray:
    """
    Fruit evidence on a plain light background.

    Saturation is the key cue: a white/grey background AND its cast shadow
    both have very low saturation, while ripe, rotten or green fruit and
    stems do not. Very dark pixels (rot, black spots) count too.
    Distance-from-background in LAB is NOT used, because soft shadows
    differ from the background in lightness and leak into the mask.
    """
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[:, :, 1], (0, 0), 1.5)
    val = cv2.GaussianBlur(hsv[:, :, 2], (0, 0), 1.5)

    b = max(2, int(min(h, w) * 0.04))
    border = np.concatenate([
        hsv[:b].reshape(-1, 3), hsv[-b:].reshape(-1, 3),
        hsv[:, :b].reshape(-1, 3), hsv[:, -b:].reshape(-1, 3),
    ])
    bg_sat = float(np.median(border[:, 1]))
    bg_val = float(np.median(border[:, 2]))

    # Otsu over the clearly coloured pixels separates "fruit colour" from
    # "tinted shadow"; never go below 55 (shadow / paper tint).
    coloured = sat[sat > bg_sat + 25]
    sat_t = bg_sat + 55.0
    if coloured.size > 500:
        otsu, _ = cv2.threshold(coloured.reshape(-1, 1), 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        sat_t = max(sat_t, min(float(otsu), bg_sat + 90.0))

    fg = (sat > sat_t) | (val < bg_val - 110)
    return fg.astype(np.uint8) * 255


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill every hole not connected to the image border (frame-padded flood)."""
    h, w = mask.shape
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return mask | holes


def create_final_mask(
    image: np.ndarray,
    background_threshold: float = 18.0,   # kept for API compatibility
    morphology_kernel: int = 7,
    reference_roi: Optional[Tuple[int, int, int, int]] = None
) -> np.ndarray:
    """
    Tomato segmentation for a plain light background.

    saturation evidence -> drop banners/reference -> close + fill holes
    -> largest central blob -> strip stem/leaves -> convex hull of the body.
    """
    if image is None:
        raise ValueError("Input image is None.")

    h, w = image.shape[:2]
    empty = np.zeros((h, w), dtype=np.uint8)

    raw = _foreground_evidence(image)
    raw = remove_edge_bands(raw)
    raw = remove_reference_region(raw, reference_roi)

    k = max(3, int(0.012 * min(h, w))) | 1
    ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, ell(max(3, k // 2) | 1))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, ell(k * 2 + 1))
    cleaned = _fill_holes(cleaned)

    contour = find_largest_valid_contour(cleaned)
    if contour is None:
        return empty

    body = empty.copy()
    cv2.drawContours(body, [contour], -1, 255, cv2.FILLED)

    # strip stem / leaves / thin attachments, then take the convex hull
    diameter = np.sqrt(4.0 * cv2.contourArea(contour) / np.pi)
    ko = int(0.16 * diameter) | 1
    opened = cv2.morphologyEx(body, cv2.MORPH_OPEN, ell(ko))
    cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        final = body
    else:
        core = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(core)
        final = empty.copy()
        cv2.drawContours(final, [hull], -1, 255, cv2.FILLED)
        # a hull far bigger than the body means something leaked in
        if np.count_nonzero(final) > 1.25 * np.count_nonzero(opened):
            final = opened
    return final


# ============================================================
# 7. CREATE OVERLAY
# ============================================================

def create_overlay(
    image: np.ndarray,
    mask: np.ndarray
) -> np.ndarray:
    """
    Create an inspection overlay.

    The detected tomato is highlighted and its boundary
    is drawn around the segmentation.
    """

    overlay = image.copy()

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return overlay

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    # Green overlay layer
    color_layer = np.zeros_like(image)
    color_layer[:, :, 1] = 255

    tomato_pixels = mask > 0

    alpha = 0.35

    if np.any(tomato_pixels):

        overlay[tomato_pixels] = cv2.addWeighted(
            image[tomato_pixels],
            1.0 - alpha,
            color_layer[tomato_pixels],
            alpha,
            0
        )

    # Draw tomato boundary
    cv2.drawContours(
        overlay,
        [largest_contour],
        contourIdx=-1,
        color=(0, 255, 0),
        thickness=2
    )

    return overlay


# ============================================================
# 8. DAY 3 MAIN SEGMENTATION FUNCTION
# ============================================================

def segment_tomato(
    image: np.ndarray,
    background_threshold: float = 18.0,
    morphology_kernel: int = 7,
    reference_roi: Optional[
        Tuple[int, int, int, int]
    ] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Main tomato segmentation function.

    Returns:

        mask:
            Binary tomato mask.

        overlay:
            Original image with segmentation overlay.
    """

    mask = create_final_mask(
        image=image,
        background_threshold=background_threshold,
        morphology_kernel=morphology_kernel,
        reference_roi=reference_roi
    )

    overlay = create_overlay(
        image,
        mask
    )

    return mask, overlay


# ============================================================
# 9. CALCULATE MASK AREA RATIO
# ============================================================

def calculate_mask_area_ratio(
    mask: np.ndarray
) -> float:
    """
    Calculate the fraction of the image occupied by the
    detected tomato mask.

    Example:

        mask area = 300,000 pixels
        image area = 1,000,000 pixels

        ratio = 0.30
    """

    if mask is None:
        return 0.0

    height, width = mask.shape[:2]

    total_pixels = height * width

    if total_pixels == 0:
        return 0.0

    fruit_pixels = np.count_nonzero(mask)

    return float(
        fruit_pixels / total_pixels
    )


# ============================================================
# 10. DAY 4 SEGMENTATION EVALUATION
# ============================================================

def evaluate_segmentation(
    mask: np.ndarray,
    min_area_ratio: float = 0.01,
    max_area_ratio: float = 0.90
) -> Tuple[bool, float, str]:
    """
    Evaluate whether the segmentation result is reasonable.

    Returns:

        fruit_found:
            True if a reasonable fruit-sized mask exists.

        mask_area_ratio:
            Fraction of the image occupied by the mask.

        segmentation_quality:
            PASS or FAIL.
    """

    if mask is None or mask.ndim != 2 or mask.size == 0:
        return False, 0.0, "FAIL"

    foreground = (mask > 0).astype(np.uint8)
    mask_area_ratio = calculate_mask_area_ratio(foreground)
    component_count, _ = cv2.connectedComponents(
        foreground,
        connectivity=8,
    )
    frame_pixels = (
        int(foreground[0, :].sum()) + int(foreground[-1, :].sum())
        + int(foreground[:, 0].sum()) + int(foreground[:, -1].sum())
    )
    # fail only if the fruit is clearly cut off by the frame
    _cs, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = max((cv2.arcLength(c, True) for c in _cs), default=0.0)
    touches_frame = perimeter <= 0 or frame_pixels > 0.25 * perimeter
    fruit_found = (
        mask_area_ratio >= min_area_ratio
        and mask_area_ratio <= max_area_ratio
        and component_count == 2
        and not touches_frame
    )

    if fruit_found:
        segmentation_quality = "PASS"
    else:
        segmentation_quality = "FAIL"

    return (
        fruit_found,
        mask_area_ratio,
        segmentation_quality
    )


# ============================================================
# 11. DAY 4 COMPLETE FUNCTION
# ============================================================

def segment_tomato_with_quality(
    image: np.ndarray,
    background_threshold: float = 18.0,
    morphology_kernel: int = 7,
    reference_roi: Optional[
        Tuple[int, int, int, int]
    ] = None
) -> Tuple[
    np.ndarray,
    np.ndarray,
    bool,
    float,
    str
]:
    """
    Day 4 tomato segmentation interface.

    Returns:

        mask
        overlay
        fruit_found
        mask_area_ratio
        segmentation_quality
    """

    mask, overlay = segment_tomato(
        image=image,
        background_threshold=background_threshold,
        morphology_kernel=morphology_kernel,
        reference_roi=reference_roi
    )

    (
        fruit_found,
        mask_area_ratio,
        segmentation_quality
    ) = evaluate_segmentation(
        mask
    )

    return (
        mask,
        overlay,
        fruit_found,
        mask_area_ratio,
        segmentation_quality
    )