from pathlib import Path
import cv2

SOURCE = Path("guava_training/sample_images")
OUTPUT = Path("guava_training/sample_preview")

OUTPUT.mkdir(parents=True, exist_ok=True)

for category in ["Anthracnose", "fruit_fly", "healthy_guava"]:

    folder = SOURCE / category

    print(f"\nCategory: {category}")

    for image_path in folder.iterdir():

        if image_path.suffix.lower() not in [".png", ".jpg", ".jpeg"]:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        preview = cv2.resize(image, (512, 512))

        output_path = OUTPUT / f"{category}_{image_path.name}"

        cv2.imwrite(str(output_path), preview)

        print("Saved:", output_path)

print("\nImage inspection preparation complete.")