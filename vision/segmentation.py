"""
AuraInspect tomato segmentation.

Pipeline:

    Original image
          |
          v
    rembg / ISNet saliency
          |
          v
    Alpha mask
          |
          v
    Otsu threshold
          |
          v
    Largest connected component
          |
          v
    Hole filling
          |
          v
    Vegetation / shadow boundary cleanup
          |
          v
    Largest component again
          |
          v
    Morphological smoothing
          |
          v
    Final fruit mask
          |
          v
    Overlay

This module keeps compatibility with the existing AuraInspect
Day 4 test interface.
"""

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_MODEL = "isnet-general-use"

# Boundary cleanup strength.
# This is relative to the detected fruit size.
BAND_FRACTION = 0.05

# Cached rembg sessions.
_SESSIONS = {}


# ============================================================
# 1. REMBG SESSION
# ============================================================

def get_session(
    model_name: str = DEFAULT_MODEL
):
    """
    Create or reuse a rembg inference session.
    """

    if model_name not in _SESSIONS:

        try:
            from rembg import new_session

        except ImportError as exc:

            raise ImportError(
                'rembg is required. '
                'Install it with: pip install "rembg[cpu]"'
            ) from exc

        _SESSIONS[model_name] = new_session(
            model_name
        )

    return _SESSIONS[model_name]



# ============================================================
# 1b. TRAINED TOMATO U-NET BACKEND (optional, added)
# ============================================================
# AURA_SEG_BACKEND = rembg (default) | auto | unet
#   rembg -> original rembg/ISNet behaviour exactly as before (DEFAULT)
#   auto  -> trained tomato U-Net first, rembg if the U-Net mask fails the quality gate
#   unet  -> U-Net only (error if unavailable)
# Use auto/unet only with a full-quality (FP32) segmentation checkpoint:
#   export AURA_SEG_CHECKPOINT=/path/to/original.pth
# Every step after the raw mask (largest component, hole fill, boundary
# cleanup, smoothing, quality gates) is unchanged.

import os as _os

_UNET = {"seg": None, "failed": False, "force_rembg": False}


def _unet_segmenter():
    """Return the cached TomatoSegmenter, or None when it cannot be used."""
    backend = _os.environ.get("AURA_SEG_BACKEND", "rembg").lower()
    if backend == "rembg" or _UNET["failed"] or _UNET["force_rembg"]:
        return None
    if _UNET["seg"] is None:
        try:
            from vision.tomato_unet.segmentation import TomatoSegmenter
            # AURA_SEG_CHECKPOINT = path to your original FP32 .pth (optional)
            ckpt = _os.environ.get("AURA_SEG_CHECKPOINT") or None
            _UNET["seg"] = TomatoSegmenter(checkpoint_path=ckpt, device="cpu")
            if not ckpt:
                print(
                    "[AuraInspect] WARNING: segmentation U-Net is the INT8-COMPRESSED "
                    "checkpoint. For full accuracy set AURA_SEG_CHECKPOINT to your "
                    "original FP32 .pth file."
                )
        except Exception as exc:
            if backend == "unet":
                raise
            _UNET["failed"] = True
            print(f"[AuraInspect] U-Net segmentation unavailable, using rembg: {exc}")
            return None
    return _UNET["seg"]


def unet_mask(image: np.ndarray) -> Optional[np.ndarray]:
    """Binary 0/255 mask from the trained U-Net, or None to fall back to rembg."""
    seg = _unet_segmenter()
    if seg is None:
        return None
    try:
        return seg.predict(image)
    except Exception as exc:
        if _os.environ.get("AURA_SEG_BACKEND", "rembg").lower() == "unet":
            raise
        print(f"[AuraInspect] U-Net segmentation failed, using rembg: {exc}")
        return None

# ============================================================
# 2. COMPUTE SALIENCY ALPHA
# ============================================================

def compute_alpha(
    image: np.ndarray,
    model_name: str = DEFAULT_MODEL
) -> np.ndarray:
    """
    Run rembg and return a grayscale foreground probability/
    alpha mask.

    255 = strong foreground
    0   = strong background
    """

    if image is None:
        raise ValueError(
            "Input image is None."
        )

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "Input image must be a BGR color image."
        )

    from PIL import Image
    from rembg import remove

    session = get_session(
        model_name
    )

    # OpenCV BGR -> RGB
    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    pil_image = Image.fromarray(
        rgb
    )

    alpha = remove(
        pil_image,
        session=session,
        only_mask=True,
        post_process_mask=False
    )

    alpha = np.asarray(
        alpha,
        dtype=np.uint8
    )

    if alpha.ndim == 3:
        alpha = alpha[:, :, 0]

    height, width = image.shape[:2]

    if alpha.shape != (
        height,
        width
    ):

        alpha = cv2.resize(
            alpha,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

    return alpha


# ============================================================
# 3. ALPHA -> BINARY MASK
# ============================================================

def alpha_to_mask(
    alpha: np.ndarray,
    threshold: Optional[int] = None
) -> np.ndarray:
    """
    Convert soft rembg alpha into a binary mask.

    If threshold is None, Otsu thresholding is used.
    """

    if alpha is None:
        raise ValueError(
            "Alpha image is None."
        )

    if threshold is not None:

        threshold = int(
            max(
                0,
                min(
                    255,
                    threshold
                )
            )
        )

        mask = (
            alpha >= threshold
        ).astype(
            np.uint8
        ) * 255

    else:

        _, mask = cv2.threshold(
            alpha,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    # Fallback for degenerate masks.
    nonzero = np.count_nonzero(
        mask
    )

    if (
        nonzero == 0
        or
        nonzero == mask.size
    ):

        mask = (
            alpha >= 127
        ).astype(
            np.uint8
        ) * 255

    return mask


# ============================================================
# 4. LARGEST COMPONENT
# ============================================================

def largest_component(
    mask: np.ndarray
) -> np.ndarray:
    """
    Keep only the largest connected foreground component.

    This is important because rembg may occasionally produce
    small disconnected regions around leaves or background.
    """

    if mask is None:
        return np.zeros(
            (0, 0),
            dtype=np.uint8
        )

    num_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    if num_labels <= 1:

        return np.zeros_like(
            mask
        )

    largest_label = 1 + int(
        np.argmax(
            stats[
                1:,
                cv2.CC_STAT_AREA
            ]
        )
    )

    result = np.zeros_like(
        mask
    )

    result[
        labels == largest_label
    ] = 255

    return result


# ============================================================
# 5. FILL HOLES
# ============================================================

def fill_holes(
    mask: np.ndarray
) -> np.ndarray:
    """
    Fill holes inside the detected fruit.

    This helps preserve tomato regions containing highlights
    or internal dark/light variations.
    """

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return mask.copy()

    result = np.zeros_like(
        mask
    )

    cv2.drawContours(
        result,
        contours,
        -1,
        255,
        cv2.FILLED
    )

    return result


# ============================================================
# 6. BOUNDARY BAND
# ============================================================

def boundary_band(
    mask: np.ndarray,
    band_px: int
) -> np.ndarray:
    """
    Return pixels close to the boundary of the mask.
    """

    distance = cv2.distanceTransform(
        (mask > 0).astype(
            np.uint8
        ),
        cv2.DIST_L2,
        5
    )

    return (
        (mask > 0)
        &
        (distance <= band_px)
    )


# ============================================================
# 7. REMOVE LEAVES / STEMS / SHADOW SPILL
# ============================================================

def remove_non_fruit_boundary(
    mask: np.ndarray,
    image: np.ndarray,
    band_fraction: float = BAND_FRACTION
) -> np.ndarray:
    """
    Clean the outer boundary of the rembg mask.

    This removes obvious:

        - green leaves
        - green stem/calyx
        - dark external shadow spill
        - bright background halo

    The interior of the fruit is deliberately left untouched.
    """

    if np.count_nonzero(
        mask
    ) == 0:

        return mask.copy()

    area = float(
        np.count_nonzero(
            mask
        )
    )

    # Estimate equivalent diameter from area.
    diameter = max(
        8.0,
        2.0 * np.sqrt(
            area / np.pi
        )
    )

    band_px = max(
        3,
        int(
            round(
                band_fraction * diameter
            )
        )
    )

    rim_px = max(
        2,
        band_px // 3
    )

    band = boundary_band(
        mask,
        band_px
    )

    rim = boundary_band(
        mask,
        rim_px
    )

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    lab = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2LAB
    )

    h, s, v = cv2.split(
        hsv
    )

    a = lab[:, :, 1]

    # --------------------------------------------------------
    # Green vegetation
    # --------------------------------------------------------

    vegetation = (
        (
            (h >= 35)
            &
            (h <= 100)
            &
            (s >= 60)
        )
        |
        (
            (h >= 30)
            &
            (h <= 110)
            &
            (s >= 45)
            &
            (a < 120)
        )
    )

    # --------------------------------------------------------
    # Dark desaturated regions
    #
    # These are likely shadow/background spill when they occur
    # directly on the outside rim.
    # --------------------------------------------------------

    shadow = (
        (v < 70)
        &
        (s < 60)
    )

    # --------------------------------------------------------
    # Bright low-saturation background halo
    # --------------------------------------------------------

    halo = (
        (s < 45)
        &
        (v > 170)
    )

    remove = np.zeros_like(
        mask,
        dtype=bool
    )

    # Green vegetation anywhere in boundary band.
    remove |= (
        band &
        vegetation
    )

    # Shadow/halo only on the narrow outer rim.
    remove |= (
        rim &
        (
            shadow |
            halo
        )
    )

    result = mask.copy()

    result[
        remove
    ] = 0

    return result


# ============================================================
# 8. SMOOTH MASK
# ============================================================

def smooth_mask(
    mask: np.ndarray,
    morphology_kernel: int = 7
) -> np.ndarray:
    """
    Smooth the segmentation boundary.

    morphology_kernel comes from the existing AuraInspect
    Day 4 API.
    """

    if np.count_nonzero(
        mask
    ) == 0:

        return mask.copy()

    # Use the project's requested kernel where possible.
    k = int(
        morphology_kernel
    )

    if k < 3:
        k = 3

    if k % 2 == 0:
        k += 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (k, k)
    )

    result = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    result = cv2.morphologyEx(
        result,
        cv2.MORPH_OPEN,
        kernel
    )

    # Very light Gaussian smoothing.
    blurred = cv2.GaussianBlur(
        result,
        (0, 0),
        sigmaX=1.2
    )

    _, result = cv2.threshold(
        blurred,
        127,
        255,
        cv2.THRESH_BINARY
    )

    return result


# ============================================================
# 9. REFERENCE / CALIBRATION REGION
# ============================================================

def remove_reference_region(
    mask: np.ndarray,
    reference_roi: Optional[
        Tuple[int, int, int, int]
    ] = None
) -> np.ndarray:
    """
    Remove an optional calibration/reference region.

    Format:

        (x, y, width, height)
    """

    if reference_roi is None:
        return mask.copy()

    x, y, width, height = (
        reference_roi
    )

    result = mask.copy()

    image_height, image_width = (
        result.shape
    )

    x1 = max(
        0,
        x
    )

    y1 = max(
        0,
        y
    )

    x2 = min(
        image_width,
        x + width
    )

    y2 = min(
        image_height,
        y + height
    )

    result[
        y1:y2,
        x1:x2
    ] = 0

    return result


# ============================================================
# 10. FINAL MASK
# ============================================================

def create_final_mask(
    image: np.ndarray,
    background_threshold: float = 18.0,
    morphology_kernel: int = 7,
    reference_roi: Optional[
        Tuple[int, int, int, int]
    ] = None,
    model_name: str = DEFAULT_MODEL,
    alpha_threshold: Optional[int] = None
) -> np.ndarray:
    """
    Complete AuraInspect tomato segmentation.

    NOTE:

    background_threshold is retained for compatibility with
    the existing Day 4 test interface.

    The actual foreground extraction is now handled by rembg,
    so this threshold is not used as a color-segmentation
    threshold.
    """

    if image is None:
        raise ValueError(
            "Input image is None."
        )

    if image.ndim != 3:
        raise ValueError(
            "Input image must be a 3-channel BGR image."
        )

    # --------------------------------------------------------
    # STEP 1
    # Neural saliency segmentation
    # --------------------------------------------------------

    mask = unet_mask(
        image
    )

    if mask is None:

        alpha = compute_alpha(
            image,
            model_name=model_name
        )

        # ----------------------------------------------------
        # STEP 2
        # Alpha -> binary mask
        # ----------------------------------------------------

        mask = alpha_to_mask(
            alpha,
            threshold=alpha_threshold
        )

    # --------------------------------------------------------
    # STEP 3
    # Keep single main object
    # --------------------------------------------------------

    mask = largest_component(
        mask
    )

    # --------------------------------------------------------
    # STEP 4
    # Fill internal holes
    # --------------------------------------------------------

    mask = fill_holes(
        mask
    )

    # --------------------------------------------------------
    # STEP 5
    # Remove leaves/stems/shadow from boundary
    # --------------------------------------------------------

    mask = remove_non_fruit_boundary(
        mask,
        image
    )

    # --------------------------------------------------------
    # STEP 6
    # Detached fragments are removed
    # --------------------------------------------------------

    mask = largest_component(
        mask
    )

    # --------------------------------------------------------
    # STEP 7
    # Fill holes again after boundary cleanup
    # --------------------------------------------------------

    mask = fill_holes(
        mask
    )

    # --------------------------------------------------------
    # STEP 8
    # Smooth boundary
    # --------------------------------------------------------

    mask = smooth_mask(
        mask,
        morphology_kernel=morphology_kernel
    )

    # --------------------------------------------------------
    # STEP 9
    # Optional calibration/reference region
    # --------------------------------------------------------

    mask = remove_reference_region(
        mask,
        reference_roi
    )

    return mask


# ============================================================
# 11. CREATE OVERLAY
# ============================================================

def create_overlay(
    image: np.ndarray,
    mask: np.ndarray
) -> np.ndarray:
    """
    Create green transparent segmentation overlay.
    """

    overlay = image.copy()

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return overlay

    largest = max(
        contours,
        key=cv2.contourArea
    )

    # --------------------------------------------------------
    # Green highlight
    # --------------------------------------------------------

    highlight = np.zeros_like(
        image
    )

    highlight[:, :, 1] = 255

    tomato_pixels = (
        mask > 0
    )

    if np.any(
        tomato_pixels
    ):

        overlay[
            tomato_pixels
        ] = cv2.addWeighted(
            image[tomato_pixels],
            0.65,
            highlight[tomato_pixels],
            0.35,
            0
        )

    # --------------------------------------------------------
    # Boundary
    # --------------------------------------------------------

    cv2.drawContours(
        overlay,
        [largest],
        -1,
        (0, 255, 0),
        2
    )

    return overlay


# ============================================================
# 12. MAIN SEGMENTATION FUNCTION
# ============================================================

def segment_tomato(
    image: np.ndarray,
    background_threshold: float = 18.0,
    morphology_kernel: int = 7,
    reference_roi: Optional[
        Tuple[int, int, int, int]
    ] = None
) -> Tuple[
    np.ndarray,
    np.ndarray
]:
    """
    Main AuraInspect segmentation interface.

    Returns:

        mask
        overlay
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

    return (
        mask,
        overlay
    )


# ============================================================
# 13. MASK AREA RATIO
# ============================================================

def calculate_mask_area_ratio(
    mask: np.ndarray
) -> float:
    """
    Calculate fraction of image occupied by fruit.
    """

    if mask is None:
        return 0.0

    height, width = (
        mask.shape[:2]
    )

    total_pixels = (
        height *
        width
    )

    if total_pixels == 0:
        return 0.0

    fruit_pixels = np.count_nonzero(
        mask
    )

    return float(
        fruit_pixels /
        total_pixels
    )


# ============================================================
# 14. SEGMENTATION QUALITY (kept from the project's original version:
#     rejects fruit cut off by the image frame and multi-blob masks)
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
# 15. DAY 4 COMPATIBLE PUBLIC FUNCTION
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
    Existing AuraInspect Day 4 API.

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

    # Rescue: if the trained U-Net mask fails the quality gate, try rembg once
    # (AURA_SEG_BACKEND=auto only). The gate itself is unchanged.
    if (
        not fruit_found
        and _os.environ.get("AURA_SEG_BACKEND", "rembg").lower() == "auto"
        and _UNET["seg"] is not None
        and not _UNET["failed"]
    ):
        _UNET["force_rembg"] = True
        try:
            mask2, overlay2 = segment_tomato(
                image=image,
                background_threshold=background_threshold,
                morphology_kernel=morphology_kernel,
                reference_roi=reference_roi
            )
            found2, ratio2, quality2 = evaluate_segmentation(mask2)
            if found2:
                mask, overlay = mask2, overlay2
                fruit_found, mask_area_ratio, segmentation_quality = (
                    found2, ratio2, quality2
                )
        except Exception as exc:
            print(f"[AuraInspect] rembg rescue failed: {exc}")
        finally:
            _UNET["force_rembg"] = False

    # Project contract (kept from the original segmentation module):
    # when segmentation fails (fruit cut off by the frame, several blobs,
    # wrong size), return an EMPTY mask, a plain overlay and ratio 0.0,
    # so nothing downstream measures a half-found fruit.
    if not fruit_found:
        mask = np.zeros_like(mask)
        overlay = image.copy()
        mask_area_ratio = 0.0

    return (
        mask,
        overlay,
        fruit_found,
        mask_area_ratio,
        segmentation_quality
    )


# ============================================================
# 16. OPTIONAL VALIDATION METRICS
# ============================================================

def fruit_color_reference(
    image: np.ndarray
) -> np.ndarray:
    """
    Red/orange proxy for validation only.

    This is NOT used to generate the segmentation mask.
    """

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    h, s, v = cv2.split(
        hsv
    )

    red_or_orange = (
        (h <= 30)
        |
        (h >= 155)
    )

    return (
        red_or_orange
        &
        (s >= 70)
        &
        (v >= 50)
    ).astype(
        np.uint8
    ) * 255


def vegetation_fraction(
    image: np.ndarray,
    mask: np.ndarray
) -> float:
    """
    Percentage of masked pixels that appear to be vegetation.

    Useful for evaluating whether leaves/stems are leaking into
    the fruit mask.
    """

    fruit_pixels = (
        mask > 0
    )

    if not np.any(
        fruit_pixels
    ):
        return 0.0

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    h, s, _ = cv2.split(
        hsv
    )

    vegetation = (
        (h >= 35)
        &
        (h <= 100)
        &
        (s >= 40)
    )

    return float(
        vegetation[
            fruit_pixels
        ].mean()
        * 100.0
    )


def mask_iou_with_proxy(
    image: np.ndarray,
    mask: np.ndarray
) -> float:
    """
    Compare segmentation with a simple red/orange color proxy.

    This is only a validation metric.
    """

    proxy = (
        fruit_color_reference(
            image
        ) > 0
    )

    detected = (
        mask > 0
    )

    union = np.logical_or(
        detected,
        proxy
    )

    if not np.any(
        union
    ):
        return 0.0

    intersection = np.logical_and(
        detected,
        proxy
    )

    return float(
        intersection.sum()
        /
        union.sum()
    )


def boundary_edge_strength(
    image: np.ndarray,
    mask: np.ndarray
) -> float:
    """
    Measure average image gradient along the detected boundary.
    """

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        return 0.0

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    grad_x = cv2.Sobel(
        gray,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    grad_y = cv2.Sobel(
        gray,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    magnitude = cv2.magnitude(
        grad_x,
        grad_y
    )

    largest = max(
        contours,
        key=cv2.contourArea
    )

    points = largest.reshape(
        -1,
        2
    )

    values = magnitude[
        points[:, 1],
        points[:, 0]
    ]

    return float(
        values.mean()
    )