import cv2
import numpy as np


REFERENCE_SIZE_MM = 50.0


def calculate_pixels_per_mm(
    reference_mask: np.ndarray,
    reference_size_mm: float | None = None,
) -> float | None:
    """
    Calculate pixels-per-mm from a square with an explicitly known side length.

    A square-shaped image feature alone does not establish its physical size.
    """
    if (
        reference_mask is None
        or reference_size_mm is None
        or not np.isfinite(reference_size_mm)
        or reference_size_mm <= 0
    ):
        return None

    mask = (reference_mask > 0).astype(np.uint8) * 255

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) <= 0:
        return None

    rectangle = cv2.minAreaRect(contour)
    (_, _), (width_px, height_px), _ = rectangle

    if width_px <= 0 or height_px <= 0:
        return None

    if min(width_px, height_px) / max(width_px, height_px) < 0.8:
        return None

    reference_side_px = (float(width_px) + float(height_px)) / 2.0

    if reference_side_px <= 0:
        return None

    return reference_side_px / float(reference_size_mm)


def measure_tomato_dimensions_px(
    tomato_mask: np.ndarray,
) -> tuple[float | None, float | None]:
    """
    Measure tomato width and length in pixels.

    Returns:
        width_px, length_px
    """
    if tomato_mask is None:
        return None, None

    mask = (tomato_mask > 0).astype(np.uint8) * 255

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None, None

    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) <= 0:
        return None, None

    rectangle = cv2.minAreaRect(contour)
    (_, _), (width_px, length_px), _ = rectangle

    if width_px <= 0 or length_px <= 0:
        return None, None

    return float(width_px), float(length_px)


def measure_tomato_size(
    tomato_mask: np.ndarray,
    pixels_per_mm: float | None,
) -> tuple[float | None, float | None, float | None]:
    """
    Measure tomato width, length and mean size.

    Returns:
        width_mm, length_mm, size_mm
    """
    if tomato_mask is None or pixels_per_mm is None:
        return None, None, None

    if not np.isfinite(pixels_per_mm) or pixels_per_mm <= 0:
        return None, None, None

    mask = (tomato_mask > 0).astype(np.uint8) * 255

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None, None, None

    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) <= 0:
        return None, None, None

    rectangle = cv2.minAreaRect(contour)
    (_, _), (width_px, length_px), _ = rectangle

    if width_px <= 0 or length_px <= 0:
        return None, None, None

    width_mm = float(width_px) / pixels_per_mm
    length_mm = float(length_px) / pixels_per_mm
    size_mm = (width_mm + length_mm) / 2.0

    if not all(np.isfinite(value) for value in (width_mm, length_mm, size_mm)):
        return None, None, None

    return width_mm, length_mm, size_mm
