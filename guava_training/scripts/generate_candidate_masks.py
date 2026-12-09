from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from vision.guava_segmentation import segment_guava


ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "guava_training" / "sample_images"
OUTPUT_DIR = ROOT / "guava_training" / "masks" / "candidates"
OVERLAY_DIR = ROOT / "guava_training" / "outputs" / "candidate_overlays"


def generate_candidate_mask(image, fruit_mask):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Possible brown damaged regions
    brown = cv2.inRange(
        hsv,
        np.array([0, 45, 20]),
        np.array([30, 255, 190])
    )

    # Very dark spots
    dark = cv2.inRange(
        hsv,
        np.array([0, 0, 0]),
        np.array([180, 255, 65])
    )

    candidates = cv2.bitwise_or(brown, dark)

    # Keep candidate defects only inside the guava
    candidates = cv2.bitwise_and(
        candidates,
        candidates,
        mask=fruit_mask
    )

    # Remove tiny isolated noise
    kernel = np.ones((3, 3), np.uint8)

    candidates = cv2.morphologyEx(
        candidates,
        cv2.MORPH_OPEN,
        kernel
    )

    candidates = cv2.morphologyEx(
        candidates,
        cv2.MORPH_CLOSE,
        kernel
    )

    return candidates


def main():

    for class_dir in INPUT_DIR.iterdir():

        if not class_dir.is_dir():
            continue

        for image_path in class_dir.iterdir():

            if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue

            image = cv2.imread(str(image_path))

            if image is None:
                print("Could not read:", image_path.name)
                continue

            fruit_mask, _, found, ratio, quality = segment_guava(image)

            if not found:
                print("Fruit segmentation failed:", image_path.name)
                continue

            defect_mask = generate_candidate_mask(
                image,
                fruit_mask
            )

            class_output = OUTPUT_DIR / class_dir.name
            class_overlay = OVERLAY_DIR / class_dir.name

            class_output.mkdir(parents=True, exist_ok=True)
            class_overlay.mkdir(parents=True, exist_ok=True)

            mask_path = class_output / f"{image_path.stem}_mask.png"
            overlay_path = class_overlay / f"{image_path.stem}_overlay.jpg"

            cv2.imwrite(str(mask_path), defect_mask)

            overlay = image.copy()
            overlay[defect_mask > 0] = [0, 0, 255]

            blended = cv2.addWeighted(
                image, 0.65,
                overlay, 0.35,
                0
            )

            cv2.imwrite(str(overlay_path), blended)

            print(
                f"Processed: {image_path.name} | "
                f"Fruit quality: {quality} | "
                f"Candidate pixels: {cv2.countNonZero(defect_mask)}"
            )


if __name__ == "__main__":
    main()