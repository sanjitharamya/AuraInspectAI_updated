from pathlib import Path
from collections import defaultdict, Counter
import re
import csv

ROOT = Path(r"C:\Users\GuavaDiseaseDataset")

groups = defaultdict(Counter)

for split in ["train", "val", "test"]:
    for image in (ROOT / split).rglob("*.png"):

        source_id = re.sub(
            r"_unsharp_clahe_augmented_\d+$",
            "",
            image.stem
        )

        category = image.parent.name
        groups[(category, source_id)][split] += 1

output = Path(__file__).parent / "corrected_source_group_audit.csv"

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    writer.writerow([
        "Category", "Source_ID", "Total_Versions",
        "Train_Count", "Val_Count", "Test_Count"
    ])

    for (category, source_id), counts in sorted(groups.items()):
        writer.writerow([
            category,
            source_id,
            sum(counts.values()),
            counts["train"],
            counts["val"],
            counts["test"]
        ])

cross = {
    key: counts for key, counts in groups.items()
    if sum(count > 0 for count in counts.values()) > 1
}

print("Total source groups:", len(groups))
print("Total images:", sum(sum(v.values()) for v in groups.values()))
print("Groups across multiple splits:", len(cross))
print("Audit saved:", output)