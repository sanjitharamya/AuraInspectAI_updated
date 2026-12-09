from pathlib import Path
import csv

# Dataset location
ROOT = Path(r"C:\Users\GuavaDiseaseDataset")

splits = ["train", "val", "test"]
categories = ["Anthracnose", "fruit_fly", "healthy_guava"]

rows = []

for split in splits:
    for category in categories:
        folder = ROOT / split / category
        images = list(folder.glob("*.png"))

        rows.append([
            split,
            category,
            len(images),
            "PNG",
            "512x512"
        ])

# Save inventory
output_file = Path(__file__).parent / "guava_dataset_inventory.csv"

with open(output_file, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Split",
        "Category",
        "Image_Count",
        "Format",
        "Dimensions"
    ])

    writer.writerows(rows)

print("\nGUAVA DATASET INVENTORY")
print("-" * 45)

for row in rows:
    print(row)

print("\nTotal images:", sum(row[2] for row in rows))
print("Inventory saved:", output_file)