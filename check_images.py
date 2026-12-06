"""
Run the REAL app pipeline (segmentation -> defect -> routing) on every image in a folder
and print one table. Nothing is saved to your CSV files.

    python check_images.py path/to/folder  [mm_per_pixel]

Example:  python check_images.py sample_images 0.25
Columns: defect % (U-Net), colour-method %, segmentation result, bin decision, review reasons.
Name files like  red_good.jpg, yellow_rotten.jpg  to see at a glance if each is routed right.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import api  # re-uses the exact config + routing the website uses
from core import routing as routing_module
from core.routing import route
from core.vision import calculate_defect_pct, inspect_image

if len(sys.argv) < 2:
    sys.exit(__doc__)

folder = Path(sys.argv[1])
mm = sys.argv[2] if len(sys.argv) > 2 else ""
files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
if not files:
    sys.exit("no images found in " + str(folder))

config = routing_module._load_config()
print(f"{'file':28}{'U-Net %':>9}{'colour %':>10}  {'seg':8}{'bin':>5}  result / reasons")
for f in files:
    img = cv2.imread(str(f))
    if img is None:
        print(f"{f.name:28} unreadable")
        continue
    scale = 1.0
    h, w = img.shape[:2]
    if max(h, w) > api.MAX_SIDE:
        scale = api.MAX_SIDE / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    vr = inspect_image(image=img, crop="tomato")
    api.apply_manual_scale(vr, mm, scale)
    api.drop_irrelevant_calibration_reason(vr, config)
    d = route(vr)
    colour = calculate_defect_pct(img, vr.mask) if vr.fruit_found else float("nan")
    unet = f"{vr.defect_pct:.2f}" if vr.defect_pct is not None else "-"
    status = f"AUTO -> Bin {d.final_bin}" if d.auto_accepted else "REVIEW"
    print(f"{f.name:28}{unet:>9}{colour:>10.2f}  {str(vr.segmentation_quality):8}"
          f"{str(d.ai_suggested_bin or '-'):>5}  {status}  {', '.join(d.review_reasons)}")
