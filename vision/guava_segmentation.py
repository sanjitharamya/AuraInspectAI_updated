"""
AuraInspect AI - Guava Segmentation
ISNet-based foreground extraction for guava images.
"""

from typing import Optional, Tuple
import cv2
import numpy as np

MODEL_NAME = "isnet-general-use"
_session = None


def get_guava_session():
    global _session
    if _session is None:
        from rembg import new_session
        _session = new_session(MODEL_NAME)
    return _session


def compute_guava_alpha(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("Input image is None.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR image.")

    from PIL import Image
    from rembg import remove

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    alpha = remove(
        Image.fromarray(rgb),
        session=get_guava_session(),
        only_mask=True,
        post_process_mask=False,
    )
    alpha = np.asarray(alpha, dtype=np.uint8)
    if alpha.ndim == 3:
        alpha = alpha[:, :, 0]

    height, width = image.shape[:2]
    if alpha.shape != (height, width):
        alpha = cv2.resize(alpha, (width, height),
                           interpolation=cv2.INTER_LINEAR)
    return alpha


def alpha_to_guava_mask(alpha: np.ndarray,
                        threshold: Optional[int] = None) -> np.ndarray:
    if alpha is None or alpha.size == 0:
        raise ValueError("Invalid alpha mask.")

    if threshold is None:
        _, mask = cv2.threshold(
            alpha, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(
            alpha, int(threshold), 255, cv2.THRESH_BINARY)

    if np.count_nonzero(mask) in (0, mask.size):
        _, mask = cv2.threshold(alpha, 127, 255, cv2.THRESH_BINARY)
    return mask


def largest_component(mask: np.ndarray) -> np.ndarray:
    if mask is None or mask.size == 0:
        raise ValueError("Invalid mask.")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros_like(mask)
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    result = np.zeros_like(mask)
    result[labels == label] = 255
    return result


def fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = np.zeros_like(mask)
    if contours:
        cv2.drawContours(result, contours, -1, 255, cv2.FILLED)
    return result


def smooth_mask(mask: np.ndarray, kernel_size: int = 7) -> np.ndarray:
    if np.count_nonzero(mask) == 0:
        return mask.copy()
    kernel_size = max(3, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    result = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    result = cv2.morphologyEx(result, cv2.MORPH_OPEN, kernel)
    blurred = cv2.GaussianBlur(result, (0, 0), sigmaX=1.2)
    _, result = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
    return result


def create_guava_mask(image: np.ndarray,
                      alpha_threshold: Optional[int] = None,
                      morphology_kernel: int = 7) -> np.ndarray:
    alpha = compute_guava_alpha(image)
    mask = alpha_to_guava_mask(alpha, threshold=alpha_threshold)
    mask = largest_component(mask)
    mask = fill_holes(mask)
    return smooth_mask(mask, morphology_kernel)


def create_guava_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    pixels = mask > 0
    highlight = np.zeros_like(image)
    highlight[:, :, 1] = 255
    if np.any(pixels):
        overlay[pixels] = cv2.addWeighted(
            image[pixels], 0.65, highlight[pixels], 0.35, 0)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(overlay, [largest], -1, (0, 255, 0), 2)
    return overlay


def calculate_guava_area_ratio(mask: np.ndarray) -> float:
    if mask is None or mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask) / mask.size)


def evaluate_guava_segmentation(
    mask: np.ndarray,
    min_area_ratio: float = 0.01,
    max_area_ratio: float = 0.90,
) -> Tuple[bool, float, str]:
    if mask is None or mask.ndim != 2 or mask.size == 0:
        return False, 0.0, "FAIL"
    ratio = calculate_guava_area_ratio(mask)
    count, _ = cv2.connectedComponents(
        (mask > 0).astype(np.uint8), connectivity=8)
    found = min_area_ratio <= ratio <= max_area_ratio and count == 2
    return found, ratio, "PASS" if found else "FAIL"


def segment_guava(
    image: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, bool, float, str]:
    if image is None:
        raise ValueError("Input image is None.")
    mask = create_guava_mask(image)
    overlay = create_guava_overlay(image, mask)
    found, ratio, quality = evaluate_guava_segmentation(mask)
    if not found:
        mask = np.zeros_like(mask)
        overlay = image.copy()
        ratio = 0.0
    return mask, overlay, found, ratio, quality
