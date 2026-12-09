from pathlib import Path
from PIL import Image, ImageDraw
import re

ROOT = Path(
    r"C:\Users\desap\OneDrive\Desktop\aura"
    r"\AuraInspectAI_Guava_Development"
    r"\GuavaDiseaseDataset_group_split\train"
)

OUTPUT = Path(__file__).parent / "augmentation_review"

OUTPUT.mkdir(exist_ok=True)

for category in ["Anthracnose", "fruit_fly", "healthy_guava"]:

    folder = ROOT / category
    groups = {}

    for image in folder.glob("*.png"):
        match = re.match(
            r"(.+)_unsharp_clahe_augmented_\d+$",
            image.stem
        )

        if match:
            groups.setdefault(match.group(1), []).append(image)

    if not groups:
        print("No image groups found:", category)
        continue

    source_id = sorted(groups)[0]
    images = sorted(groups[source_id])

    sheet = Image.new("RGB", (1200, 900), "white")
    draw = ImageDraw.Draw(sheet)

    for i, path in enumerate(images[:8]):
        img = Image.open(path).convert("RGB")
        img.thumbnail((280, 370))

        x = (i % 4) * 300
        y = (i // 4) * 440

        sheet.paste(img, (x, y + 40))
        draw.text((x + 5, y + 10), path.name, fill="black")

    sheet.save(OUTPUT / f"{category}_review.png")
    print("Created:", category)

print("Review images saved:", OUTPUT)