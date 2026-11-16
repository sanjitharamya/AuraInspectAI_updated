import cv2
import numpy as np

from core.size_measurement import (
    REFERENCE_SIZE_MM,
    calculate_pixels_per_mm,
    measure_tomato_dimensions_px,
    measure_tomato_size,
)


def make_square_mask(size=100, start=50, end=150):
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[start // 2:end // 2, start // 2:end // 2] = 255
    return mask


def test_reference_size_constant():
    assert REFERENCE_SIZE_MM == 50.0


def test_reference_calibration_from_square():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (149, 149), 255, -1)

    pixels_per_mm = calculate_pixels_per_mm(mask, REFERENCE_SIZE_MM)

    assert pixels_per_mm is not None
    assert abs(pixels_per_mm - 2.0) < 0.05


def test_reference_calibration_rejects_empty_mask():
    mask = np.zeros((200, 200), dtype=np.uint8)

    assert calculate_pixels_per_mm(mask, REFERENCE_SIZE_MM) is None


def test_reference_calibration_rejects_non_square_mask():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (149, 99), 255, -1)

    assert calculate_pixels_per_mm(mask, REFERENCE_SIZE_MM) is None


def test_tomato_dimensions_px():
    mask = np.zeros((100, 120), dtype=np.uint8)
    cv2.rectangle(mask, (20, 25), (69, 74), 255, -1)

    width_px, length_px = measure_tomato_dimensions_px(mask)

    assert width_px == 49.0
    assert length_px == 49.0


def test_tomato_dimensions_px_rejects_empty_mask():
    mask = np.zeros((100, 100), dtype=np.uint8)

    width_px, length_px = measure_tomato_dimensions_px(mask)

    assert width_px is None
    assert length_px is None


def test_tomato_size_measurement():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (50, 75), (149, 124), 255, -1)

    width_mm, length_mm, size_mm = measure_tomato_size(
        mask,
        pixels_per_mm=2.0,
    )

    assert width_mm is not None
    assert length_mm is not None
    assert size_mm is not None

    assert abs(width_mm - 25.0) < 1.0
    assert abs(length_mm - 50.0) < 1.0
    assert abs(size_mm - 37.5) < 1.0


def test_tomato_measurement_rejects_invalid_calibration():
    mask = np.ones((100, 100), dtype=np.uint8)

    result = measure_tomato_size(mask, pixels_per_mm=None)

    assert result == (None, None, None)


def test_tomato_measurement_rejects_nonfinite_converted_dimensions():
    mask = np.ones((100, 100), dtype=np.uint8)

    result = measure_tomato_size(
        mask,
        pixels_per_mm=float(np.nextafter(0.0, 1.0)),
    )

    assert result == (None, None, None)


def test_reference_calibration_returns_expected_pixels_per_mm():
    mask = np.zeros((120, 120), dtype=np.uint8)
    cv2.rectangle(mask, (20, 20), (69, 69), 255, -1)

    pixels_per_mm = calculate_pixels_per_mm(mask, REFERENCE_SIZE_MM)

    assert pixels_per_mm == 49.0 / REFERENCE_SIZE_MM


def test_reference_calibration_works_with_different_pixel_size():
    mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (149, 149), 255, -1)

    pixels_per_mm = calculate_pixels_per_mm(mask, REFERENCE_SIZE_MM)

    assert pixels_per_mm is not None
    assert abs(pixels_per_mm - 2.0) < 0.05

    mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (249, 249), 255, -1)

    pixels_per_mm = calculate_pixels_per_mm(mask, REFERENCE_SIZE_MM)

    assert pixels_per_mm is not None
    assert abs(pixels_per_mm - 4.0) < 0.05


def test_tomato_measurement_is_independent_of_contour_position():
    mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(mask, (120, 80), (219, 179), 255, -1)

    width_mm, length_mm, size_mm = measure_tomato_size(
        mask,
        pixels_per_mm=2.0,
    )

    assert width_mm is not None
    assert length_mm is not None
    assert size_mm is not None

    assert abs(width_mm - 50.0) < 1.0
    assert abs(length_mm - 50.0) < 1.0
    assert abs(size_mm - 50.0) < 1.0


from core.reference_detection import detect_reference_square


def test_reference_square_detection():
    image = np.full((300, 300, 3), 255, dtype=np.uint8)

    cv2.rectangle(
        image,
        (80, 80),
        (179, 179),
        (0, 0, 0),
        3,
    )

    mask = detect_reference_square(image)

    assert mask is not None
    assert np.count_nonzero(mask) > 0


def test_reference_square_detection_rejects_empty_image():
    image = np.zeros((0, 0, 3), dtype=np.uint8)

    assert detect_reference_square(image) is None


def test_reference_detection_candidate_does_not_prove_calibration():
    image = np.full((300, 300, 3), 255, dtype=np.uint8)

    cv2.rectangle(
        image,
        (50, 50),
        (149, 149),
        (0, 0, 0),
        3,
    )

    reference_mask = detect_reference_square(image)

    assert reference_mask is not None
    assert calculate_pixels_per_mm(reference_mask) is None


def test_reference_detection_rejects_plain_white_background():
    image = np.full((300, 300, 3), 255, dtype=np.uint8)

    mask = detect_reference_square(image)

    assert mask is None


def test_reference_square_detection_rejects_square_against_dark_scene():
    image = np.full((300, 300, 3), (30, 30, 30), dtype=np.uint8)
    cv2.rectangle(image, (80, 80), (179, 179), (255, 255, 255), -1)
    cv2.rectangle(image, (80, 80), (179, 179), (0, 0, 0), 3)

    assert detect_reference_square(image) is None


def test_reference_square_detection_requires_white_a4_background():
    image = np.full((300, 300, 3), (90, 90, 90), dtype=np.uint8)
    cv2.rectangle(image, (80, 80), (179, 179), (0, 0, 0), 3)

    assert detect_reference_square(image) is None


def test_reference_shape_alone_does_not_establish_physical_scale():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (149, 149), 255, -1)

    assert calculate_pixels_per_mm(mask) is None
    assert calculate_pixels_per_mm(mask, REFERENCE_SIZE_MM) == 99.0 / 50.0


def test_reference_calibration_rejects_nonpositive_or_nonfinite_size():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (149, 149), 255, -1)

    assert calculate_pixels_per_mm(mask, 0.0) is None
    assert calculate_pixels_per_mm(mask, float("nan")) is None


def test_current_vision_contract_has_no_calibration_without_reference():
    from core.vision import inspect_array

    image = np.full((300, 300, 3), 255, dtype=np.uint8)
    cv2.circle(image, (150, 150), 75, (30, 30, 220), -1)

    result = inspect_array(image, "tomato")

    assert result.calibration_valid is False
    assert result.width_mm is None
    assert result.length_mm is None
    assert result.size_mm is None
    assert "calibration_invalid" in result.review_reasons


def test_inspection_does_not_infer_calibration_from_square_geometry(monkeypatch):
    import core.vision as vision

    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (59, 59), (0, 0, 0), 2)

    tomato_mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(tomato_mask, (50, 75), (149, 124), 255, -1)

    monkeypatch.setattr(
        vision,
        "segment_tomato_with_quality",
        lambda image: (
            tomato_mask,
            image.copy(),
            True,
            0.25,
            "good",
        ),
    )

    result = vision.inspect_array(image, "tomato")

    assert result.fruit_found is True
    assert result.calibration_valid is False
    assert result.width_px is not None
    assert result.length_px is not None
    assert result.width_mm is None
    assert result.length_mm is None
    assert result.size_mm is None
    assert "calibration_invalid" in result.review_reasons