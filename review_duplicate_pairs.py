from pathlib import Path
from PIL import Image, ImageDraw
import csv

DATASET = Path(r"C:\Users\GuavaDiseaseDataset")

REPORT = Path(
    r"C:\Users\desap\OneDrive\Desktop\aura\AuraInspectAI_Guava_Development\visual_duplicate_candidates.txt"
)

OUTPUT = Path(__file__).parent / "duplicate_review"

OUTPUT.mkdir(exist_ok=True)

pairs = []

for line in REPORT.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue

    import ast
    pairs.append(ast.literal_eval(line))

for index, pair in enumerate(pairs, start=1):

    split_a, path_a, split_b, path_b, distance = pair

    image_a = Image.open(path_a).convert("RGB")
    image_b = Image.open(path_b).convert("RGB")

    image_a.thumbnail((400, 400))
    image_b.thumbnail((400, 400))

    canvas = Image.new("RGB", (850, 470), "white")

    canvas.paste(image_a, (10, 50))
    canvas.paste(image_b, (440, 50))

    draw = ImageDraw.Draw(canvas)

    draw.text((10, 10), f"A: {split_a} | {Path(path_a).parent.name}", fill="black")
    draw.text((440, 10), f"B: {split_b} | {Path(path_b).parent.name}", fill="black")

    draw.text((10, 440), f"Pair {index} | Distance: {distance}", fill="black")

    canvas.save(OUTPUT / f"pair_{index:02d}.jpg")

print("Created comparison images:", len(pairs))
print("Location:", OUTPUT)