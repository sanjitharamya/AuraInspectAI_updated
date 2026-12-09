from pathlib import Path
from collections import defaultdict, Counter
import random
import csv
import shutil
import re

# Source dataset and safe output copy
SOURCE_ROOT = Path(r"C:\Users\GuavaDiseaseDataset")
OUTPUT_ROOT = Path(r"C:\Users\desap\OneDrive\Desktop\aura\AuraInspectAI_Guava_Development\GuavaDiseaseDataset_group_split")
SEED = 42
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# Recognises files such as:
# 83_unsharp_clahe_augmented_1.png
# 20230622_152956_unsharp_clahe_augmented_3.png
AUGMENTED_PATTERN = re.compile(r"^(?P<source_id>.+)_unsharp_clahe_augmented_\d+$")

def main():
    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(f"Dataset folder not found: {SOURCE_ROOT}")
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_ROOT}\n"
            "Rename/delete that output folder yourself only after checking it."
        )

    # Collect every image by (category, original source ID).
    groups = defaultdict(list)
    for split in SPLITS:
        split_dir = SOURCE_ROOT / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing split folder: {split_dir}")
        for image in split_dir.rglob("*"):
            if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            category = image.parent.name
            match = AUGMENTED_PATTERN.match(image.stem)
            if not match:
                raise ValueError(
                    f"Cannot derive source ID from filename: {image.name}\n"
                    "Stop and inspect this filename pattern before splitting."
                )
            source_id = match.group("source_id")
            groups[(category, source_id)].append(image)

    # Deterministic, category-stratified split at SOURCE-GROUP level.
    rng = random.Random(SEED)
    assignment = {}
    categories = sorted({category for category, _ in groups})

    for category in categories:
        keys = [key for key in groups if key[0] == category]
        rng.shuffle(keys)
        n = len(keys)
        n_train = round(0.70 * n)
        n_val = round(0.15 * n)
        # Remaining groups go to test.
        for key in keys[:n_train]:
            assignment[key] = "train"
        for key in keys[n_train:n_train + n_val]:
            assignment[key] = "val"
        for key in keys[n_train + n_val:]:
            assignment[key] = "test"

    # Copy files; the original dataset is never changed.
    manifest_path = OUTPUT_ROOT / "group_split_manifest.csv"
    OUTPUT_ROOT.mkdir(parents=True)
    image_counts = Counter()
    group_counts = Counter()

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Category", "Source_ID", "Assigned_Split", "Image_Count"])
        for key in sorted(groups):
            category, source_id = key
            split = assignment[key]
            records = groups[key]
            destination_dir = OUTPUT_ROOT / split / category
            destination_dir.mkdir(parents=True, exist_ok=True)
            for source_file in records:
                destination = destination_dir / source_file.name
                if destination.exists():
                    raise FileExistsError(f"Filename collision: {destination}")
                shutil.copy2(source_file, destination)
                image_counts[(split, category)] += 1
            group_counts[(split, category)] += 1
            writer.writerow([category, source_id, split, len(records)])

    # Verify no source group appears in more than one output split.
    verify = defaultdict(set)
    for (category, source_id), split in assignment.items():
        verify[(category, source_id)].add(split)
    leakage = [key for key, splits in verify.items() if len(splits) > 1]

    print("NEW DATASET CREATED:", OUTPUT_ROOT)
    print("Source groups:", len(groups))
    print("Images copied:", sum(len(v) for v in groups.values()))
    print("Groups crossing splits:", len(leakage))
    print("\nGroup counts by split and category:")
    for split in SPLITS:
        for category in categories:
            print(
                f"{split:5s} | {category:14s} | "
                f"groups={group_counts[(split, category)]:3d} | "
                f"images={image_counts[(split, category)]:4d}"
            )
    print("\nManifest:", manifest_path)
    if leakage:
        raise RuntimeError("Leakage verification failed.")
    print("PASS: every source group is assigned to exactly one split.")
    print("Original dataset was not modified.")

if __name__ == "__main__":
    main()
