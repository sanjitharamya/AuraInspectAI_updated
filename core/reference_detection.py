import cv2
import numpy as np


BACKGROUND_MATCH_THRESHOLD = 18.0
WHITE_A4_MIN_LIGHTNESS = 200.0


def detect_reference_square(image: np.ndarray) -> np.ndarray | None:
    """
    Find square-shaped candidates on a white-A4 background.

    The returned shape is not proof of the candidate's physical size and
    must not be used by itself to calibrate measurements.
    """
    if image is None or image.size == 0:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    height, width = gray.shape
    border = max(1, int(min(height, width) * 0.05))
    border_pixels = np.concatenate(
        (
            lab[:border].reshape(-1, 3),
            lab[height - border :].reshape(-1, 3),
            lab[:, :border].reshape(-1, 3),
            lab[:, width - border :].reshape(-1, 3),
        ),
        axis=0,
    )
    background_color = np.median(border_pixels, axis=0)

    if background_color[0] < WHITE_A4_MIN_LIGHTNESS:
        return None

    # Detect dark drawn-square boundaries against the white A4 background.
    edges = cv2.Canny(gray, 50, 150)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    candidates = []

    image_area = image.shape[0] * image.shape[1]

    for contour in contours:
        area = cv2.contourArea(contour)

        if area <= 0:
            continue

        if area > image_area * 0.20:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter <= 0:
            continue

        polygon = cv2.approxPolyDP(
            contour,
            0.04 * perimeter,
            True,
        )

        if len(polygon) != 4:
            continue

        x, y, width, height = cv2.boundingRect(polygon)

        if width <= 0 or height <= 0:
            continue

        aspect_ratio = width / float(height)

        if not 0.80 <= aspect_ratio <= 1.20:
            continue

        polygon_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(polygon_mask, [polygon], -1, 255, thickness=-1)
        interior_distance = cv2.distanceTransform(
            polygon_mask,
            cv2.DIST_L2,
            5,
        )
        interior = interior_distance > min(width, height) * 0.2

        if not np.any(interior):
            continue

        interior_color = np.median(lab[interior], axis=0)
        if np.linalg.norm(interior_color - background_color) > BACKGROUND_MATCH_THRESHOLD:
            continue

        candidates.append((area, polygon))

    if not candidates:
        return None

    _, polygon = max(candidates, key=lambda item: item[0])

    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(mask, [polygon], -1, 255, thickness=-1)

    return mask
