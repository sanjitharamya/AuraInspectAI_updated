"""
Print everything that decides how the models behave. Run from the project folder:

    python diagnose.py
Send the whole output to whoever is helping you.
"""
import os, sys, platform
from pathlib import Path

print("python", sys.version.split()[0], platform.platform())
for mod in ("torch", "segmentation_models_pytorch", "numpy", "cv2", "rembg", "onnxruntime"):
    try:
        m = __import__(mod)
        print(f"{mod:30}", getattr(m, "__version__", "ok"))
    except Exception as e:
        print(f"{mod:30} NOT AVAILABLE ({type(e).__name__})")

print("\nAURA_* environment variables currently set (these override defaults):")
found = [f"  {k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("AURA_")]
print("\n".join(found) if found else "  (none)")


def describe(path):
    path = Path(path)
    if not path.exists():
        return "MISSING"
    kind = "?"
    try:
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=True)
        kind = "INT8-COMPRESSED (lossy)" if isinstance(ck, dict) and ck.get("__aura_quantized_checkpoint__") == 1 else "FP32 (full quality)"
    except Exception as e:
        kind = f"unreadable ({type(e).__name__})"
    return f"{path.stat().st_size/1e6:.1f} MB, {kind}"


from vision import defect_model as dm
print("\nDEFECT model file :", dm.MODEL_PATH, "->", describe(dm.MODEL_PATH))
print("defect mode       :", dm.MODE, "| imagenet-norm:", dm.USE_IMAGENET_NORM, "| flip-TTA:", dm.USE_FLIP_TTA,
      "| exclude calyx:", dm.EXCLUDE_CALYX, "| threshold:", dm.DEFECT_THRESHOLD)
print("defect available  :", dm.is_available())

seg_env = os.environ.get("AURA_SEG_CHECKPOINT")
seg_path = Path(seg_env) if seg_env else Path("vision/tomato_unet/segmentation/model/tomato_segmentation.pth")
print("\nSEGMENTATION file :", seg_path, "->", describe(seg_path))
print("segmentation mode :", os.environ.get("AURA_SEG_BACKEND", "rembg"))
print("\nModel files in ./models :", [p.name for p in Path("models").glob("*")] if Path("models").exists() else "folder missing")
