import cv2
import numpy as np

from core.vision import calculate_defect_pct


def make_tomato_image():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    image[:] = (0, 0, 255)  # red in BGR
    return image


def make_tomato_mask():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 100), 60, 255, -1)
    return mask


def test_clean_uniform_tomato_has_near_zero_defect():
    image = make_tomato_image()
    mask = make_tomato_mask()

    defect_pct = calculate_defect_pct(image, mask)

    assert defect_pct < 1.0


def test_background_outside_fruit_mask_does_not_inflate_defect():
    mask = make_tomato_mask()
    defect_percentages = []

    for background in ((0, 0, 0), (255, 255, 255)):
        image = np.full((200, 200, 3), background, dtype=np.uint8)
        cv2.circle(image, (100, 100), 60, (0, 0, 255), -1)

        defect_percentages.append(calculate_defect_pct(image, mask))

    assert all(defect_pct < 1.0 for defect_pct in defect_percentages)
    assert abs(defect_percentages[0] - defect_percentages[1]) < 0.1


def test_small_dark_defect_increases_defect_percentage():
    image = make_tomato_image()
    mask = make_tomato_mask()

    cv2.circle(image, (100, 100), 10, (20, 20, 20), -1)

    defect_pct = calculate_defect_pct(image, mask)

    assert defect_pct > 0.0
    assert defect_pct < 10.0


def test_smooth_low_saturation_shadow_is_not_counted_as_dark_defect():
    image = np.full((200, 200, 3), (0, 0, 200), dtype=np.uint8)
    mask = make_tomato_mask()

    y, x = np.indices(image.shape[:2])
    distance = np.hypot((x - 130) / 35, (y - 100) / 50)
    alpha = np.clip((1.0 - distance) * 0.6, 0.0, 1.0)
    shadow = np.array((45, 45, 45), dtype=np.float32)
    image = np.round(
        image * (1.0 - alpha[:, :, np.newaxis])
        + shadow * alpha[:, :, np.newaxis]
    ).astype(np.uint8)

    defect_pct = calculate_defect_pct(image, mask)

    assert defect_pct < 0.5


def test_uniform_low_light_tomato_is_not_marked_entirely_as_defective():
    image = np.full((200, 200, 3), (0, 0, 55), dtype=np.uint8)
    mask = make_tomato_mask()

    defect_pct = calculate_defect_pct(image, mask)

    assert defect_pct < 1.0


def _disk_mask(size=300, radius=80):
    y, x = np.indices((size, size))
    return (((x - size // 2) ** 2 + (y - size // 2) ** 2) <= radius ** 2).astype(np.uint8) * 255


def _solid(colour_bgr, size=300):
    image = np.empty((size, size, 3), dtype=np.uint8)
    image[:] = colour_bgr
    return image


def test_green_calyx_at_top_is_not_a_defect():
    image = _solid((40, 40, 210))
    mask = _disk_mask()
    image[75:100, 120:180] = (40, 130, 60)  # green calyx near the top of the fruit

    assert calculate_defect_pct(image, mask) < 1.0


def test_specular_glare_is_not_a_defect():
    image = _solid((40, 40, 210))
    mask = _disk_mask()
    y, x = np.indices(mask.shape)
    glare = ((x - 120) ** 2 + (y - 130) ** 2) <= 14 ** 2
    image[glare] = (250, 250, 250)

    assert calculate_defect_pct(image, mask) < 1.0


def test_orange_tomato_is_not_marked_defective():
    image = _solid((20, 110, 235))  # orange in BGR

    assert calculate_defect_pct(image, _disk_mask()) < 1.0


def test_large_dark_rot_patch_is_detected():
    image = _solid((40, 40, 210))
    mask = _disk_mask()
    y, x = np.indices(mask.shape)
    patch = ((x - 165) ** 2 + (y - 165) ** 2) <= 28 ** 2
    image[patch] = (20, 35, 55)

    assert calculate_defect_pct(image, mask) > 5.0
