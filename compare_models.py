"""
Compare the options on YOUR photos so the best setup can be chosen from evidence.

    python compare_models.py path/to/photo_folder

For every photo it prints:
  seg-unet / seg-rembg : did each segmenter pass the quality check, and its area ratio
  IoU                  : how much the two masks agree (1.0 = identical)
  defect enhanced / original / colour : defect % from each method on the U-Net (or rembg) mask
and saves side-by-side pictures to ./compare_out/  (left = U-Net outline, right = rembg outline).
Tell the helper which outline is right for each photo and what the real defect level is.
"""
import os, sys
from pathlib import Path

import cv2
import numpy as np

from core.vision import calculate_defect_pct
from vision import defect_model as dm
import vision.segmentation as sg

if len(sys.argv) < 2:
    sys.exit(__doc__)

files = sorted(p for p in Path(sys.argv[1]).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
out = Path("compare_out"); out.mkdir(exist_ok=True)


def seg(img, backend):
    os.environ["AURA_SEG_BACKEND"] = backend
    try:
        return sg.segment_tomato_with_quality(img)
    except Exception as e:
        return None, img.copy(), False, 0.0, f"ERR {type(e).__name__}"


print(f"{'photo':24}{'unet':>7}{'rembg':>7}{'IoU':>6}  {'enhanced%':>9}{'original%':>10}{'colour%':>8}")
for f in files:
    img = cv2.imread(str(f))
    if img is None:
        continue
    h, w = img.shape[:2]
    if max(h, w) > 1600:
        k = 1600 / max(h, w)
        img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    mu, ou, fu, ru, qu = seg(img, "unet")
    mr, orr, fr, rr, qr = seg(img, "rembg")
    iou = float("nan")
    if mu is not None and mr is not None and fu and fr:
        a, b = mu > 0, mr > 0
        iou = np.count_nonzero(a & b) / max(np.count_nonzero(a | b), 1)
    mask = mu if fu else (mr if fr else None)
    vals = ["-", "-", "-"]
    if mask is not None:
        vals[2] = f"{calculate_defect_pct(img, mask):.2f}"
        if dm.is_available():
            for i, mode in enumerate(("enhanced", "original")):
                dm.MODE = mode
                try:
                    vals[i] = f"{dm.calculate_defect_pct_model(img, mask):.2f}"
                except Exception as e:
                    vals[i] = "err"
    print(f"{f.name[:23]:24}{('PASS' if fu else 'FAIL'):>7}{('PASS' if fr else 'FAIL'):>7}{iou:>6.2f}  {vals[0]:>9}{vals[1]:>10}{vals[2]:>8}")
    cv2.imwrite(str(out / f"{f.stem}_unet_vs_rembg.jpg"), np.hstack([ou, orr]))
print("\nPictures saved in", out.resolve())
