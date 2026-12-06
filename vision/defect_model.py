"""
AuraInspect defect segmentation with the trained U-Net.

Checkpoint: models/defect_unet_best_20261008_174717.pth
    keys: model_state_dict, encoder_name (resnet18), image_size (256), best_val_loss
    1 output channel (defect probability, sigmoid).

How the raw model output is made safer (v2):
  1. flip test-time augmentation  - average the image and its mirror image
  2. hysteresis threshold         - a defect blob is kept only if it contains
                                    at least one clearly confident pixel
  3. rim excluded                 - the fruit edge is unreliable
  4. stem / calyx excluded        - the green calyx and the scar around it are
                                    not defects (the old colour method did this
                                    too, the model has no such rule)
  5. % is measured on the inspected surface (rim and calyx removed)

torch / segmentation-models-pytorch are imported lazily, so the rest of the
app still works when they are not installed. core/vision.py cross-checks this
model against the old colour method and sends disagreements to human review.
"""

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

_ORIGINAL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "defect_unet_best_20261008_174717.pth"
)
# INT8-compressed copy shipped with the project; used only when the original
# FP32 checkpoint is not present in models/.
_PACKAGED_PATH = (
    Path(__file__).resolve().parent
    / "tomato_unet"
    / "defect_detection"
    / "model"
    / "tomato_defect_unet.pth"
)

MODEL_PATH = Path(
    os.environ.get(
        "AURA_DEFECT_MODEL_PATH",
        _ORIGINAL_PATH if _ORIGINAL_PATH.exists() else _PACKAGED_PATH,
    )
)


def _decode_quantized(ckpt):
    """Rebuild FP32 tensors from the INT8 'compact' checkpoint format."""
    if isinstance(ckpt, dict) and ckpt.get("__aura_quantized_checkpoint__") == 1:
        import torch

        decoded = {}
        for key, tensor in ckpt["state_dict"].items():
            if key in ckpt["scales"]:
                decoded[key] = tensor.to(torch.float32) * float(ckpt["scales"][key])
            else:
                decoded[key] = tensor
        return {"model_state_dict": decoded, **ckpt.get("metadata", {})}
    return ckpt

# --- tunables (all can be set from the shell, no code edit needed) ---------
# pixel counts as defect above this probability
DEFECT_THRESHOLD = float(os.environ.get("AURA_DEFECT_THRESHOLD", "0.5"))
# a blob must contain at least one pixel above this to be kept
CONFIDENT_THRESHOLD = float(os.environ.get("AURA_DEFECT_CONFIDENT", "0.75"))
# blobs smaller than this fraction of the fruit are noise
MIN_BLOB_FRACTION = float(os.environ.get("AURA_DEFECT_MIN_BLOB", "0.002"))
# AURA_DEFECT_MODE:
#   enhanced (default) - this project's pipeline (flip-TTA, hysteresis, rim + calyx excluded)
#   original           - the plain pipeline the model was trained/validated with:
#                        /255 input, threshold 0.5, 3x3 open/close, blobs >= 35 px,
#                        % of the whole fruit mask
MODE = os.environ.get("AURA_DEFECT_MODE", "enhanced").lower()
USE_FLIP_TTA = os.environ.get("AURA_DEFECT_TTA", "1") != "0"
# largest share of the fruit that may be excluded as stem/calyx
MAX_CALYX_FRACTION = float(os.environ.get("AURA_DEFECT_MAX_CALYX", "0.25"))
EXCLUDE_CALYX = os.environ.get("AURA_DEFECT_EXCLUDE_CALYX", "1") != "0"

# ASSUMPTION: the checkpoint does not record how the training images were
# normalised. ImageNet mean/std is the usual choice for a pretrained ResNet
# encoder. If your training code used plain "image / 255", set
# AURA_DEFECT_IMAGENET_NORM=0.
USE_IMAGENET_NORM = os.environ.get("AURA_DEFECT_IMAGENET_NORM", "1") != "0"

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_state = {"model": None, "device": "cpu", "size": 256}


def is_available() -> bool:
    """True when the weights file exists and torch + smp can be imported.

    Set AURA_DEFECT_MODEL=off to force the old colour method only.
    """
    if os.environ.get("AURA_DEFECT_MODEL", "on").lower() == "off":
        return False
    if not MODEL_PATH.exists():
        return False
    try:
        import torch  # noqa: F401
        import segmentation_models_pytorch  # noqa: F401
    except ImportError:
        return False
    return True


def _load():
    if _state["model"] is not None:
        return _state["model"]

    import torch
    import segmentation_models_pytorch as smp

    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    except TypeError:  # very old torch without weights_only
        ckpt = torch.load(MODEL_PATH, map_location=device)

    if isinstance(ckpt, dict) and ckpt.get("__aura_quantized_checkpoint__") == 1:
        print(
            "[AuraInspect] WARNING: defect model is the INT8-COMPRESSED checkpoint "
            f"({MODEL_PATH.name}). It is lossy; put your original FP32 file at "
            "models/defect_unet_best_20261008_174717.pth for full accuracy."
        )
    ckpt = _decode_quantized(ckpt)

    size = ckpt.get("image_size", 256)
    if isinstance(size, (tuple, list)):
        size = size[0]
    size = max(32, (int(size) // 32) * 32)  # U-Net needs a multiple of 32

    model = smp.Unet(
        encoder_name=ckpt.get("encoder_name", "resnet18"),
        encoder_weights=None,  # real weights come from the checkpoint
        in_channels=3,
        classes=1,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    _state.update(model=model, device=device, size=size)
    return model


def _forward(model, rgb_resized: np.ndarray) -> np.ndarray:
    import torch

    x = rgb_resized.astype(np.float32) / 255.0
    if USE_IMAGENET_NORM:
        x = (x - _IMAGENET_MEAN) / _IMAGENET_STD
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0).float()
    t = t.to(_state["device"])
    with torch.no_grad():
        return torch.sigmoid(model(t))[0, 0].cpu().numpy()


def predict_probability(image_bgr: np.ndarray) -> np.ndarray:
    """Float32 (H, W) defect-probability map for a BGR image."""
    model = _load()
    size = _state["size"]
    h, w = image_bgr.shape[:2]

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)

    prob = _forward(model, rgb)
    if USE_FLIP_TTA:
        prob = 0.5 * (prob + _forward(model, rgb[:, ::-1])[:, ::-1])

    return cv2.resize(prob.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def _ellipse(size: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def stem_calyx_zone(image_bgr: np.ndarray, fruit_mask: np.ndarray) -> np.ndarray:
    """
    Boolean mask of the green calyx / stem and the scar around it.

    Seeds are green pixels in the top part of the fruit; the seed region is
    grown by a distance proportional to the fruit size so the grey/brown stem
    scar around the green parts is covered too. If there is no green at all
    (stem already removed) nothing is excluded.
    """
    fruit = fruit_mask > 0
    fruit_px = int(np.count_nonzero(fruit))
    if fruit_px == 0:
        return np.zeros(fruit.shape, bool)

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # Calyx / stem seeds: green or yellow-olive pixels that are clearly shifted
    # away from the fruit's OWN colour. Judged relative to the fruit so that
    # yellow, orange and green tomatoes are not mistaken for "all calyx".
    signed_hue = np.where(h > 90, h - 180.0, h.astype(np.float32))
    body = fruit & (s >= 60) & (v >= 40)
    if np.count_nonzero(body) >= 50:
        median_hue = float(np.median(signed_hue[body]))
    else:
        median_hue = 0.0
    green = (
        (h >= 15) & (h <= 95) & (s >= 45) & (v <= 235) & fruit
        & ((signed_hue - median_hue) >= 14.0)
    )

    ys, _ = np.where(fruit)
    top = int(ys.min())
    height = int(ys.max()) - top + 1
    zone = np.zeros(fruit.shape, bool)
    zone[top: top + int(0.40 * height), :] = True

    seeds = green & zone
    if np.count_nonzero(seeds) < max(30, int(0.0005 * fruit_px)):
        return np.zeros(fruit.shape, bool)

    root = np.sqrt(fruit_px)
    near = max(15, int(0.07 * root))   # always excluded around green parts
    far = max(25, int(0.15 * root))    # grey/brown scar pixels reached up to here
    seeds_u8 = seeds.astype(np.uint8) * 255
    grown_near = cv2.dilate(seeds_u8, _ellipse(2 * near + 1)) > 0
    grown_far = cv2.dilate(seeds_u8, _ellipse(2 * far + 1)) > 0

    # the scar is pale / low-colour compared with the red fruit; real defects
    # (dark, brown, mouldy) are handled by the model everywhere else
    scar_like = (s < 110) & (v < 240) & fruit
    zone_mask = grown_near | (scar_like & grown_far)
    # close tiny gaps so the excluded area has no holes
    zone_mask = cv2.morphologyEx(zone_mask.astype(np.uint8) * 255,
                                 cv2.MORPH_CLOSE, _ellipse(9)) > 0
    result = zone_mask & zone & fruit
    # Sanity cap: a real calyx is a small part of the fruit. If the zone is
    # huge, the fruit colour was probably misread - exclude nothing and let
    # the model decide instead of hiding a big part of the fruit.
    if np.count_nonzero(result) > MAX_CALYX_FRACTION * fruit_px:
        return np.zeros(fruit.shape, bool)
    return result


def predict_defect_mask(
    image_bgr: np.ndarray,
    fruit_mask: np.ndarray,
    threshold: Optional[float] = None,
    return_inspected: bool = False,
):
    """
    Binary (0/255) defect mask on the inspected part of the fruit.
    With return_inspected=True also returns the inspected-surface mask.
    """
    thr = DEFECT_THRESHOLD if threshold is None else threshold
    fruit = (fruit_mask > 0).astype(np.uint8) * 255
    fruit_px = int(np.count_nonzero(fruit))
    if fruit_px == 0:
        z = np.zeros(fruit.shape, np.uint8)
        return (z, z.astype(bool)) if return_inspected else z

    rim = max(3, int(0.03 * np.sqrt(fruit_px)))
    inner = cv2.erode(fruit, _ellipse(2 * rim + 1)) > 0
    if np.count_nonzero(inner) < 0.2 * fruit_px:
        inner = fruit > 0

    inspected = inner.copy()
    if EXCLUDE_CALYX:
        inspected &= ~stem_calyx_zone(image_bgr, fruit_mask)

    prob = predict_probability(image_bgr)
    weak = ((prob >= thr) & inspected).astype(np.uint8) * 255

    # hysteresis: keep a blob only if it has a confident core and is not tiny
    min_area = max(20, int(MIN_BLOB_FRACTION * fruit_px))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    cleaned = np.zeros_like(weak)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        blob = labels == i
        if prob[blob].max() >= max(CONFIDENT_THRESHOLD, thr):
            cleaned[blob] = 255

    return (cleaned, inspected) if return_inspected else cleaned


_ORIG = {"det": None}


def calculate_defect_pct_original(image_bgr: np.ndarray, fruit_mask: np.ndarray) -> float:
    """Plain pipeline from the packaged model (see AURA_DEFECT_MODE)."""
    from vision.tomato_unet.defect_detection import (
        TomatoDefectDetector,
        calculate_defect_pct as _pct,
    )

    if _ORIG["det"] is None:
        _ORIG["det"] = TomatoDefectDetector(checkpoint_path=MODEL_PATH, device="cpu")
    fruit = (fruit_mask > 0).astype(np.uint8) * 255
    mask = _ORIG["det"].predict(image_bgr, fruit_mask=fruit)
    return float(_pct(fruit, mask))


def calculate_defect_pct_model(image_bgr: np.ndarray, fruit_mask: np.ndarray) -> float:
    """Defect % of the inspected fruit surface (rim and calyx excluded)."""
    if MODE == "original":
        if int(np.count_nonzero(fruit_mask)) == 0:
            return 0.0
        return calculate_defect_pct_original(image_bgr, fruit_mask)
    if int(np.count_nonzero(fruit_mask)) == 0:
        return 0.0
    defect, inspected = predict_defect_mask(image_bgr, fruit_mask, return_inspected=True)
    area = int(np.count_nonzero(inspected))
    if area == 0:
        return 0.0
    return float(100.0 * np.count_nonzero(defect) / area)