from pathlib import Path
import csv
import random
import sys

import cv2

from vision.guava_segmentation import segment_guava


# ============================================================
# CONFIGURATION
# ============================================================

# Dataset is inside AuraInspectAI_Guava_Development
DATASET_DIR = Path("GuavaDiseaseDataset_group_split")

# Output folder
OUTPUT_DIR = Path("outputs/guava_isnet_test")

SAMPLE_COUNT = 20
RANDOM_SEED = 42

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


# ============================================================
# MAIN TEST FUNCTION
# ============================================================

def main():

    random.seed(RANDOM_SEED)

    print("\n======================================")
    print(" AURAINSPECT AI - GUAVA ISNET TEST")
    print("======================================\n")

    # Check dataset
    if not DATASET_DIR.exists():
        print("ERROR: Dataset folder not found!")
        print("Expected location:", DATASET_DIR.resolve())
        sys.exit(1)

    train_dir = DATASET_DIR / "train"

    if not train_dir.exists():
        print("ERROR: Training folder not found!")
        sys.exit(1)

    # Collect images from all training classes
    image_paths = []

    for class_folder in sorted(train_dir.iterdir()):

        if class_folder.is_dir():

            for image_path in class_folder.iterdir():

                if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                    image_paths.append(image_path)

    print("Dataset location:", DATASET_DIR.resolve())
    print("Total training images found:", len(image_paths))

    if not image_paths:
        print("ERROR: No images found!")
        sys.exit(1)

    # Select random sample
    sample_images = random.sample(
        image_paths,
        min(SAMPLE_COUNT, len(image_paths))
    )

    # Create output folders
    masks_dir = OUTPUT_DIR / "masks"
    overlays_dir = OUTPUT_DIR / "overlays"

    masks_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    print("\nOutput folder:", OUTPUT_DIR.resolve())
    print("\nStarting segmentation...\n")

    successful = 0
    failed = 0

    report = []

    # ========================================================
    # PROCESS IMAGES
    # ========================================================

    for index, image_path in enumerate(sample_images, start=1):

        print(f"\nProcessing image {index}/{len(sample_images)}")
        print("Image:", image_path.name)

        image = cv2.imread(str(image_path))

        if image is None:

            print("ERROR: Could not read image.")

            failed += 1

            report.append({
                "image": image_path.name,
                "class": image_path.parent.name,
                "fruit_found": False,
                "area_ratio": 0,
                "quality": "IMAGE_READ_ERROR"
            })

            continue

        try:

            mask, overlay, fruit_found, area_ratio, quality = (
                segment_guava(image)
            )

            # Avoid filename collisions between classes
            filename = (
                f"{image_path.parent.name}_{image_path.stem}"
            )

            # Save binary mask
            cv2.imwrite(
                str(masks_dir / f"{filename}_mask.png"),
                mask
            )

            # Save overlay
            cv2.imwrite(
                str(overlays_dir / f"{filename}_overlay.jpg"),
                overlay
            )

            if fruit_found:
                successful += 1
            else:
                failed += 1

            report.append({
                "image": image_path.name,
                "class": image_path.parent.name,
                "fruit_found": fruit_found,
                "area_ratio": round(area_ratio, 4),
                "quality": quality
            })

            print("Segmentation:", quality)
            print("Fruit detected:", fruit_found)
            print("Area ratio:", round(area_ratio, 4))

        except Exception as error:

            failed += 1

            print("SEGMENTATION ERROR:", str(error))

            report.append({
                "image": image_path.name,
                "class": image_path.parent.name,
                "fruit_found": False,
                "area_ratio": 0,
                "quality": "ERROR"
            })

    # ========================================================
    # SAVE CSV REPORT
    # ========================================================

    report_path = OUTPUT_DIR / "segmentation_report.csv"

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "class",
                "fruit_found",
                "area_ratio",
                "quality"
            ]
        )

        writer.writeheader()
        writer.writerows(report)

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n")
    print("======================================")
    print("          TEST SUMMARY")
    print("======================================")

    print("Images processed :", len(sample_images))
    print("Successful       :", successful)
    print("Failed           :", failed)

    if sample_images:
        print(
            "Basic pass rate  :",
            f"{successful / len(sample_images) * 100:.2f}%"
        )

    print("\nResults saved at:")
    print(OUTPUT_DIR.resolve())

    print("\n======================================")
    print("             TEST COMPLETE")
    print("======================================")


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    main()