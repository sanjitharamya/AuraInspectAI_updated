"""
Debug the defect % for ONE image.  Run from the project folder:

    python debug_defect.py path/to/tomato.jpg

Prints the old colour-method %, the final U-Net % (stem/calyx and rim
excluded, flip-TTA, confident-blob filter) for several thresholds and both
input normalisations, and whether the app would send the fruit to review.
Saves pictures to ./debug_out/  (red = defect, blue = excluded stem/calyx).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from core.vision import _defect_limit, calculate_defect_pct
from vision.segmentation import segment_tomato_with_quality
from vision import defect_model

if len(sys.argv) < 2:
    sys.exit("usage: python debug_defect.py path/to/image.jpg")

image = cv2.imread(sys.argv[1])
if image is None:
    sys.exit("could not read image")

h, w = image.shape[:2]
if max(h, w) > 1600:  # same idea as api.py MAX_SIDE
    s = 1600 / max(h, w)
    image = cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

out = Path("debug_out")
out.mkdir(exist_ok=True)

mask, overlay, found, ratio, quality = segment_tomato_with_quality(image)
print(f"segmentation: found={found} quality={quality} area_ratio={ratio:.3f}")
cv2.imwrite(str(out / "1_segmentation_overlay.png"), overlay)
if not found:
    sys.exit("fruit not found - nothing to measure")

limit = _defect_limit()
heur = calculate_defect_pct(image, mask)
print(f"\nOLD colour method defect %: {heur:.2f}   (limit {limit:g}%)")

if not defect_model.is_available():
    sys.exit("\nU-Net not available (weights/torch/smp missing) - app uses the colour method only.")

calyx = defect_model.stem_calyx_zone(image, mask)
print(f"stem/calyx zone excluded: {100 * calyx.sum() / max((mask > 0).sum(), 1):.1f}% of the fruit")

raw = {}
for label, norm in (("imagenet-norm", True), ("plain /255", False)):
    defect_model.USE_IMAGENET_NORM = norm
    raw[label] = defect_model.predict_probability(image)

ths = [0.5, 0.6, 0.7, 0.8]
print("\nFINAL U-Net defect %  (rows = input scaling, columns = threshold)")
print(f"{'':16}" + "".join(f"{t:>8}" for t in ths))
for label, p in raw.items():
    defect_model.predict_probability = lambda im, p=p: p
    row = ""
    for t in ths:
        d, insp = defect_model.predict_defect_mask(image, mask, threshold=t, return_inspected=True)
        row += f"{100 * np.count_nonzero(d) / max(np.count_nonzero(insp), 1):8.2f}"
    print(f"{label:16}{row}")

# what the app itself would do (default settings = imagenet-norm, thr 0.5)
defect_model.predict_probability = lambda im: raw["imagenet-norm"]
defect_model.USE_IMAGENET_NORM = True
model_pct = defect_model.calculate_defect_pct_model(image, mask)
disagree = (model_pct > limit) != (heur > limit)
print(f"\nApp result: defect {model_pct:.2f}%  | colour method {heur:.2f}%  | "
      f"{'DISAGREE -> sent to REVIEW' if disagree else 'agree -> automatic'}")

d, insp = defect_model.predict_defect_mask(image, mask, return_inspected=True)
vis = image.copy()
vis[(mask > 0) & ~insp] = (0.5 * vis[(mask > 0) & ~insp] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
vis[d > 0] = (0.4 * vis[d > 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
cv2.imwrite(str(out / "2_final_defects_red__excluded_blue.png"), vis)
for label, p in raw.items():
    cv2.imwrite(str(out / ("3_raw_prob_" + label.replace(" ", "_").replace("/", "") + ".png")),
                (p * 255).astype(np.uint8))
print(f"\nPictures saved in {out.resolve()}")