from pathlib import Path
import csv
import cv2

ROOT = Path(__file__).resolve().parents[2]

MASK_DIR = ROOT / "guava_training" / "masks" / "candidates"

OUTPUT_DIR = ROOT / "guava_training" / "outputs"

REPORT_PATH = OUTPUT_DIR / "mask_quality_report.csv"


def evaluate_mask(mask_path):

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        return None

    total_pixels = mask.size
    defect_pixels = cv2.countNonZero(mask)

    defect_percentage = (
        defect_pixels / total_pixels
    ) * 100

    if defect_percentage == 0:
        status = "EMPTY MASK"

    elif defect_percentage > 20:
        status = "EXCESSIVELY LARGE MASK"

    elif defect_percentage < 0.1:
        status = "VERY SMALL MASK"

    else:
        status = "REVIEW"

    return {
        "image": mask_path.stem,
        "defect_pixels": defect_pixels,
        "total_pixels": total_pixels,
        "defect_percentage": round(defect_percentage, 2),
        "status": status
    }


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for class_dir in MASK_DIR.iterdir():

        if not class_dir.is_dir():
            continue

        for mask_path in class_dir.glob("*_mask.png"):

            result = evaluate_mask(mask_path)

            if result is None:
                continue

            result["class"] = class_dir.name

            if class_dir.name == "healthy_guava":

                if result["defect_percentage"] > 0.5:
                    result["status"] = "HEALTHY IMAGE FLAGGED"

            results.append(result)

    columns = [
        "image",
        "class",
        "defect_pixels",
        "total_pixels",
        "defect_percentage",
        "status"
    ]

    with open(REPORT_PATH, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nMASK QUALITY REPORT")
    print("-" * 45)

    print("Total masks:", len(results))

    for result in results:
        print(
            result["class"],
            "|",
            result["image"],
            "|",
            result["defect_percentage"],
            "%",
            "|",
            result["status"]
        )

    print("\nReport saved at:")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
    