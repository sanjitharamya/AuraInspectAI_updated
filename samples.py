"""Realistic synthetic tomato photos for the built-in samples.

A tomato is rendered as a shaded 3-D ellipsoid (diffuse + specular light, skin
texture, soft contact shadow, sepals/calyx) on a white studio background, so the
samples go through the REAL segmentation / defect / routing code instead of
showing hard-coded numbers.

    render_sample("a")  clean tomato            (sharp, large, almost no defect)
    render_sample("b")  blurry tomato           (out of focus -> image-quality review)
    render_sample("c")  bruised / rotten patch  (visible defect above 5% -> Bin 4)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

W, H = 720, 600


def _smooth_noise(shape, cell, rng):
    h, w = shape
    small = rng.random((max(2, h // cell + 2), max(2, w // cell + 2))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _normalize(v):
    return v / (np.linalg.norm(v) + 1e-9)


def _calyx_layer(cx, cy, a, rng):
    """Green sepals + stem stub as (BGR float layer, alpha)."""
    layer = np.zeros((H, W, 3), np.float32)
    alpha = np.zeros((H, W), np.float32)
    n = 6
    for i in range(n):
        th = 2 * np.pi * i / n + rng.uniform(-0.18, 0.18) + 0.3
        length = a * rng.uniform(0.42, 0.62)
        half = a * 0.055
        dx, dy = np.cos(th), np.sin(th) * 0.5          # foreshortened (seen from the side)
        px, py = -np.sin(th) * 0.5, np.cos(th)
        tip = (cx + dx * length, cy + dy * length + length * 0.10)
        mid = (cx + dx * length * 0.5 + rng.uniform(-3, 3), cy + dy * length * 0.5 - length * 0.08)
        pts = np.array([
            (cx + px * half, cy + py * half * 0.5),
            (mid[0] + px * half * 1.3, mid[1] + py * half * 0.7),
            tip,
            (mid[0] - px * half * 1.3, mid[1] - py * half * 0.7),
            (cx - px * half, cy - py * half * 0.5),
        ], np.float32)
        shade = rng.uniform(0.75, 1.1)
        colour = (np.array([52, 128, 62]) * shade).clip(0, 255)
        tmp = np.zeros((H, W), np.uint8)
        cv2.fillPoly(tmp, [pts.astype(np.int32)], 255, cv2.LINE_AA)
        m = tmp.astype(np.float32) / 255
        layer = layer * (1 - m[..., None]) + colour * m[..., None]
        alpha = np.maximum(alpha, m)
        cv2.line(layer, (int(cx), int(cy)), (int(tip[0]), int(tip[1])), (35, 90, 40), 1, cv2.LINE_AA)
    # stem stub
    cv2.line(layer, (int(cx), int(cy)), (int(cx + a * 0.03), int(cy - a * 0.22)), (45, 105, 70), max(3, int(a * 0.05)), cv2.LINE_AA)
    cv2.circle(layer, (int(cx), int(cy)), max(3, int(a * 0.055)), (60, 140, 80), -1, cv2.LINE_AA)
    stem = np.zeros((H, W), np.uint8)
    cv2.line(stem, (int(cx), int(cy)), (int(cx + a * 0.03), int(cy - a * 0.22)), 255, max(3, int(a * 0.05)), cv2.LINE_AA)
    cv2.circle(stem, (int(cx), int(cy)), max(3, int(a * 0.055)), 255, -1, cv2.LINE_AA)
    alpha = np.maximum(alpha, stem.astype(np.float32) / 255)
    layer = cv2.GaussianBlur(layer, (0, 0), 0.7)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.7)
    return layer, alpha


def render_synthetic(kind: str = "a", seed: int = 11) -> np.ndarray:
    kind = kind.lower()
    rng = np.random.default_rng(seed + ord(kind))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    cx, cy = W * 0.5, H * 0.55
    a, b = W * 0.27, H * 0.285
    ang = np.arctan2((yy - cy) / b, (xx - cx) / a)
    wob = 1 + 0.022 * np.sin(3 * ang + 0.7) + 0.012 * np.sin(5 * ang + 2.0)
    r = np.sqrt(((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2) / wob

    # ---- background + soft contact shadow -----------------------------------
    img = np.full((H, W, 3), 252.0, np.float32)
    shadow = np.zeros((H, W), np.float32)
    cv2.ellipse(shadow, (int(cx + a * 0.18), int(cy + b * 0.95)), (int(a * 0.95), int(b * 0.2)), 0, 0, 360, 1, -1)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 20)
    img *= (1 - 0.26 * shadow)[..., None]

    # ---- height field -> surface normals ------------------------------------
    z = np.sqrt(np.clip(1 - r ** 2, 0, 1))
    dimple = np.exp(-(((xx - cx) / (a * 0.38)) ** 2 + ((yy - (cy - b * 0.80)) / (b * 0.20)) ** 2))
    z = z - 0.20 * dimple + 0.010 * np.sin(3 * ang + 1.0) * r
    z = cv2.GaussianBlur(z, (0, 0), 2.5)
    k = (a + b) / 2
    gx, gy = np.gradient(z, axis=1) * k, np.gradient(z, axis=0) * k
    nrm = np.dstack([-gx, -gy, np.ones_like(z)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)

    light = _normalize(np.array([-0.45, -0.60, 0.66]))
    view = np.array([0, 0, 1.0])
    half = _normalize(light + view)
    diffuse = np.clip(nrm @ light, 0, 1)
    ndh = np.clip(nrm @ half, 0, 1)
    spec = 0.62 * ndh ** 70 + 0.10 * ndh ** 9

    # ---- skin colour ---------------------------------------------------------
    height = np.clip(z, 0, 1)
    top = np.clip((cy - yy) / b, 0, 1)                         # shoulders are more orange
    base = np.empty((H, W, 3), np.float32)
    base[..., 0] = 34 + 6 * height
    base[..., 1] = 38 + 30 * top + 14 * height
    base[..., 2] = 168 + 40 * height + 14 * top
    mottle = (_smooth_noise((H, W), 38, rng) - 0.5) * 0.16
    fine = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.8) * 3.2
    shade = 0.30 + 0.80 * diffuse
    rim = (np.clip(r, 0, 1) ** 4)[..., None] * 0.22              # darker, deeper red at the edge
    fruit = base * (shade[..., None] + mottle[..., None]) * (1 - rim)
    fruit += fine[..., None]

    # ---- defects -------------------------------------------------------------
    if kind == "a":                                                # a couple of tiny freckles only
        for fx, fy, fr in [(0.18, 0.12, 2.4), (-0.30, 0.34, 1.8)]:
            cv2.circle(fruit, (int(cx + a * fx), int(cy + b * fy)), 2, (30, 40, 60), -1, cv2.LINE_AA)
    if kind == "c":
        dcx, dcy = cx + a * 0.36, cy + b * 0.12
        d = np.sqrt(((xx - dcx) / (a * 0.40)) ** 2 + ((yy - dcy) / (b * 0.40)) ** 2)
        n1 = _smooth_noise((H, W), 22, rng) - 0.5
        n2 = _smooth_noise((H, W), 9, rng) - 0.5
        blob = np.clip(1.15 - d + 0.75 * n1 + 0.25 * n2, 0, 1)
        core = np.clip((blob - 0.28) / 0.25, 0, 1)                  # sunken dark rot
        halo = np.clip(blob / 0.28, 0, 1) * (1 - core)
        rot_col = np.array([34, 52, 74], np.float32) * (0.75 + 0.5 * _smooth_noise((H, W), 5, rng))[..., None]
        halo_col = np.array([40, 82, 140], np.float32)
        fruit = fruit * (1 - 0.8 * halo[..., None]) + halo_col * 0.8 * halo[..., None]
        fruit = fruit * (1 - core[..., None]) + rot_col * core[..., None]
        spec *= (1 - np.clip(core * 1.5, 0, 1))
        for fx, fy, fr in [(-0.28, 0.20, 6), (-0.10, 0.45, 4), (0.05, -0.20, 3)]:
            m = np.zeros((H, W), np.float32)
            cv2.circle(m, (int(cx + a * fx), int(cy + b * fy)), fr, 1, -1, cv2.LINE_AA)
            m = cv2.GaussianBlur(m, (0, 0), 1.2)
            fruit = fruit * (1 - m[..., None]) + np.array([22, 30, 44], np.float32) * m[..., None]

    fruit += (spec * 255)[..., None] * np.array([1.0, 1.0, 1.0], np.float32)

    # ---- composite fruit, then calyx ----------------------------------------
    edge = np.clip((1 - r) * k / 1.6, 0, 1)                         # anti-aliased silhouette
    img = img * (1 - edge[..., None]) + fruit * edge[..., None]
    layer, alpha = _calyx_layer(cx + a * 0.01, cy - b * 0.80, a, rng)
    img = img * (1 - alpha[..., None]) + layer * alpha[..., None]

    # ---- camera: mild grain, and defocus for the "blurry" sample ------------
    img += rng.normal(0, 1.2, img.shape).astype(np.float32)
    out = np.clip(img, 0, 255).astype(np.uint8)
    if kind == "b":
        out = cv2.GaussianBlur(out, (0, 0), 9)
    return out


# ---------------------------------------------------------------------------
# Real photos (preferred). Put JPG/PNG files in  sample_images/  next to this
# file. If a file is missing, the synthetic tomato above is used instead.
#   a = fresh.jpg   b = fresh.jpg (blurred)   c = rotten.jpg
# ---------------------------------------------------------------------------
SAMPLE_DIR = Path(__file__).resolve().parent / "sample_images"
REAL_PHOTO = {"a": "fresh.jpg", "b": "fresh.jpg", "c": "rotten.jpg"}
# Scale so every photo's fruit is ~360 px wide: that is ~62 mm at the 0.17 mm/px
# the sample endpoint uses, i.e. a realistic tomato size.
REAL_SCALE = {"fresh.jpg": 1.75}


def _real_photo(kind: str):
    name = REAL_PHOTO.get(kind)
    path = SAMPLE_DIR / name if name else None
    if path is None or not path.exists():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = REAL_SCALE.get(name, min(W / w, H / h, 1.0))
    scale = min(scale, W / w, H / h)                       # always fit the canvas
    img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                     interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    # letterbox on the photo's own background colour -> fixed 720x600, no stretching
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    bg = tuple(int(v) for v in np.median(border, axis=0))
    ph, pw = img.shape[:2]
    top, left = (H - ph) // 2, (W - pw) // 2
    canvas = cv2.copyMakeBorder(img, top, H - ph - top, left, W - pw - left,
                                cv2.BORDER_CONSTANT, value=bg)
    if kind == "b":                                        # out of focus -> image-quality review
        canvas = cv2.GaussianBlur(canvas, (0, 0), 9)
    return canvas


def render_sample(kind: str = "a") -> np.ndarray:
    """Real photo if available, otherwise the synthetic tomato."""
    kind = kind.lower()
    photo = _real_photo(kind)
    return photo if photo is not None else render_synthetic(kind)