import cv2
import numpy as np

from vision.segmentation import segment_tomato_with_quality
from vision.segmentation import evaluate_segmentation

def test_segments_simple_red_object_on_white_background():
    image = np.full((400, 400, 3), 255, dtype=np.uint8)
    cv2.circle(image, (200, 200), 90, (30, 30, 220), -1)
    expected_mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(expected_mask, (200, 200), 90, 255, -1)

    mask, overlay, found, ratio, quality = segment_tomato_with_quality(image)
    intersection = np.count_nonzero((mask > 0) & (expected_mask > 0))
    union = np.count_nonzero((mask > 0) | (expected_mask > 0))

    assert found is True
    assert quality == "PASS"
    assert 0.01 <= ratio <= 0.90
    assert intersection / union > 0.95
    assert set(np.unique(mask)).issubset({0, 255})
    assert overlay.shape == image.shape
def test_empty_mask_fails_segmentation_quality_check():
    mask = np.zeros((400, 400), dtype=np.uint8)

    found, ratio, quality = evaluate_segmentation(mask)

    assert found is False
    assert ratio == 0.0
    assert quality == "FAIL"


def test_disconnected_foreground_components_fail_segmentation_quality():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (70, 100), 30, 255, -1)
    cv2.rectangle(mask, (130, 80), (170, 120), 255, -1)

    found, ratio, quality = evaluate_segmentation(mask)

    assert found is False
    assert ratio > 0.01
    assert quality == "FAIL"


def test_mask_touching_image_frame_fails_segmentation_quality():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (15, 100), 40, 255, -1)

    found, _, quality = evaluate_segmentation(mask)

    assert found is False
    assert quality == "FAIL"


def test_clipped_tomato_at_image_edge_fails_segmentation():
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    cv2.circle(image, (190, 100), 60, (30, 30, 220), -1)

    mask, _, found, ratio, quality = segment_tomato_with_quality(image)

    assert found is False
    assert ratio == 0.0
    assert quality == "FAIL"
    assert not np.any(mask)


def test_white_background_cast_shadow_is_excluded_from_tomato_mask():
    image = np.full((400, 400, 3), 255, dtype=np.uint8)
    cv2.ellipse(image, (225, 285), (115, 24), 0, 0, 360, (170, 170, 170), -1)
    cv2.circle(image, (200, 190), 90, (30, 30, 220), -1)

    expected_mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(expected_mask, (200, 190), 90, 255, -1)

    mask, _, found, _, quality = segment_tomato_with_quality(image)

    intersection = np.count_nonzero((mask > 0) & (expected_mask > 0))
    union = np.count_nonzero((mask > 0) | (expected_mask > 0))

    assert found is True
    assert quality == "PASS"
    assert intersection / union > 0.95


def test_white_background_reference_outline_is_excluded_from_tomato_mask():
    image = np.full((400, 400, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (25, 25), (125, 125), (0, 0, 0), 3)
    cv2.circle(image, (250, 250), 70, (30, 30, 220), -1)

    mask, _, found, _, quality = segment_tomato_with_quality(image)
    reference_region = mask[20:130, 20:130]

    assert found is True
    assert quality == "PASS"
    assert not np.any(reference_region)