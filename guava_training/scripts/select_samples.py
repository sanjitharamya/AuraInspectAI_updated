from pathlib import Path
import random
import shutil

SOURCE = Path("GuavaDiseaseDataset_group_split/train")
DESTINATION = Path("guava_training/sample_images")

CLASSES = [
    "Anthracnose",
    "fruit_fly",
    "healthy_guava"
]

SAMPLE_COUNT = 5
random.seed(42)

for category in CLASSES:
    source_folder = SOURCE / category
    destination_folder = DESTINATION / category
    destination_folder.mkdir(parents=True, exist_ok=True)

    images = [
        p for p in source_folder.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]

    selected = random.sample(
        images, min(SAMPLE_COUNT, len(images))
    )

    for image in selected:
        shutil.copy2(image, destination_folder / image.name)

    print(f"{category}: selected {len(selected)} images")

print("\nSample selection complete.")