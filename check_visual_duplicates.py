from pathlib import Path
import cv2
import numpy as np

DATASET = Path(r"C:\Users\GuavaDiseaseDataset")
SPLITS = ["train", "val", "test"]
THRESHOLD = 6

def calculate_phash(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    resized = cv2.resize(image, (32, 32))
    dct = cv2.dct(np.float32(resized))
    low_frequency = dct[:8, :8]

    median = np.median(low_frequency.flatten()[1:])
    bits = low_frequency > median

    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)

    return value


images = []

for split in SPLITS:
    for path in (DATASET / split).rglob("*.png"):
        phash = calculate_phash(path)

        if phash is not None:
            images.append((split, path, phash))

print("Images processed:", len(images))

similar_pairs = []

for i, (split_a, path_a, hash_a) in enumerate(images):
    for split_b, path_b, hash_b in images[i + 1:]:
        if split_a == split_b:
            continue

        distance = (hash_a ^ hash_b).bit_count()

        if distance <= THRESHOLD:
            similar_pairs.append(
                (split_a, str(path_a), split_b, str(path_b), distance)
            )

output = Path(__file__).parent / "visual_duplicate_candidates.txt"

with output.open("w", encoding="utf-8") as file:
    for pair in similar_pairs:
        file.write(str(pair) + "\n")

print("Cross-split similar-image candidates:", len(similar_pairs))
print("Review threshold:", THRESHOLD)
print("Report saved:", output)
print("Note: These are candidates, not confirmed duplicates.")