from pathlib import Path
from collections import defaultdict
import re
import csv

ROOT = Path(r"C:\Users\GuavaDiseaseDataset")

groups = defaultdict(list)

for split in ["train", "val", "test"]:
    for image in (ROOT / split).rglob("*.png"):

        match = re.match(r"^(\d+)_", image.name)

        if match:
            source_id = match.group(1)
            category = image.parent.name

            groups[(category, source_id)].append(split)

leaks = []

for (category, source_id), splits in groups.items():
    if len(set(splits)) > 1:
        leaks.append((category, source_id, sorted(set(splits))))

print("Total category-specific groups:", len(groups))
print("Groups appearing across splits:", len(leaks))

for leak in leaks:
    print(leak)

output = Path(__file__).parent / "corrected_group_analysis.csv"

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Category", "Source_ID", "Splits"])
    writer.writerows(leaks)

print("Report saved:", output)