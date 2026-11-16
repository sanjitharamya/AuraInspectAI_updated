import cv2
import numpy as np


def calculate_blur_score(image):
    """
    Calculate image sharpness using Laplacian variance.
    Higher values generally indicate a sharper image.

    The score is measured on the fruit region (everything that is not the
    white background), because a mostly flat white photo would otherwise
    score low even when the fruit itself is perfectly sharp.
    Falls back to the whole image if no clear foreground is found.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray < 235)
    if len(xs) >= 0.02 * gray.size:
        gray = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def calculate_brightness(image):
    """
    Calculate average image brightness.
    Range: approximately 0-255.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def calculate_brightness_std(image):
    """
    Calculate brightness variation.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(np.std(gray))


def get_image_dimensions(image):
    """
    Return image width and height.
    """
    height, width = image.shape[:2]
    return width, height


def evaluate_image_quality(image):
    """
    Calculate basic image-quality metrics.
    """

    blur_score = calculate_blur_score(image)
    brightness = calculate_brightness(image)
    brightness_std = calculate_brightness_std(image)
    width, height = get_image_dimensions(image)

    return {
        "blur_score": blur_score,
        "brightness": brightness,
        "brightness_std": brightness_std,
        "width": width,
        "height": height,
    }