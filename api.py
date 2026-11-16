"""AuraInspect AI - thin FastAPI layer over the existing core/ and vision/ code.

Run from the project root:
    pip install -r requirements-api.txt
    uvicorn api:app --reload
Then open http://127.0.0.1:8000

Nothing in core/ or vision/ is modified. This file only:
  * decodes the uploaded image and calls inspect_image(image, crop)
  * applies the manual mm-per-pixel scale (until the A4 reference square is wired in)
  * calls route(), stores the record with the existing CSV storage, returns JSON
"""
from __future__ import annotations

import base64
import math
from pathlib import Path

import cv2
import numpy as np
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.batch import create_batch, load_batches, save_batch
import core.routing as routing_module
from core.routing import route
from core.size_measurement import measure_tomato_size
from core.storage import (
    create_inspection_record,
    load_inspection_records,
    save_human_review,
    save_inspection_record,
)
from core.vision import inspect_image
from explanation import explain_decision
from samples import render_sample

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_SIDE = 1600  # downscale very large photos for speed
IMAGE_DIR = Path("data/images")  # same relative root as the CSV files in core/storage.py

REVIEW_LABELS = {
    "image_quality": "Image quality needs checking",
    "segmentation_failure": "Fruit could not be segmented reliably",
    "segmentation_uncertain": "Segmentation or measurements are not validated",
    "calibration_invalid": "Size calibration is missing or invalid",
    "defect_boundary": "Defect percentage is near a routing threshold",
    "size_boundary": "Size grading thresholds are not configured",
    "below_minimum_size": "Fruit is below the configured minimum size",
}

# Size cut-offs live in config/size_thresholds.yaml so core/ and its tests stay untouched.
SIZE_RULES_FILE = BASE_DIR / "config" / "size_thresholds.yaml"
_original_load_config = routing_module._load_config


def _load_config_with_size_rules():
    config = _original_load_config()
    if SIZE_RULES_FILE.exists():
        extra = yaml.safe_load(SIZE_RULES_FILE.read_text(encoding="utf-8")) or {}
        config.setdefault("size_thresholds", {}).update(extra.get("size_thresholds", {}))
        config.setdefault("review_margins", {}).update(extra.get("review_margins", {}))
    return config


routing_module._load_config = _load_config_with_size_rules

app = FastAPI(title="AuraInspect AI")


# ----------------------------------------------------------------- helpers
def _num(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _int(value):
    x = _num(value)
    return int(x) if x is not None else None


def _labels(codes):
    return [REVIEW_LABELS.get(c, c.replace("_", " ").title()) for c in codes if c]


def _codes(text):
    return [c for c in str(text or "").split(";") if c]


def apply_manual_scale(vision_result, mm_per_pixel, image_scale):
    """Use the mm-per-pixel value typed in the UI to compute the size.

    image_scale < 1 means the image was shrunk before inspection, so one
    pixel of the inspected image covers mm_per_pixel / image_scale millimetres.
    """
    mm = _num(mm_per_pixel)
    if mm is None or mm <= 0 or not vision_result.fruit_found or vision_result.mask is None:
        return
    pixels_per_mm = image_scale / mm
    width_mm, length_mm, size_mm = measure_tomato_size(vision_result.mask, pixels_per_mm)
    if size_mm is None:
        return
    vision_result.width_mm = width_mm
    vision_result.length_mm = length_mm
    vision_result.size_mm = size_mm
    vision_result.calibration_valid = True
    vision_result.review_reasons = [
        r for r in vision_result.review_reasons if r != "calibration_invalid"
    ]


def drop_irrelevant_calibration_reason(vision_result, config):
    """Defect-first routing: size does not matter for Bin 4."""
    low = float(config["routing"]["thresholds"]["defect_low_pct"])
    if vision_result.defect_pct is not None and vision_result.defect_pct > low:
        vision_result.review_reasons = [
            r for r in vision_result.review_reasons if r != "calibration_invalid"
        ]


def explain(vision_result, decision, config):
    limit = float(config["routing"]["thresholds"]["defect_low_pct"])
    d = vision_result.defect_pct
    if d is None:
        return ""
    if d > limit:
        text = f"defect {d:.1f}% > {limit:g}%"
    else:
        text = f"defect {d:.1f}% <= {limit:g}%"
        if vision_result.size_mm:
            text += f" · size {vision_result.size_mm:.0f} mm"
    if decision.ai_suggested_bin and decision.final_bin:
        text += f" → Bin {decision.final_bin}"
    elif decision.ai_suggested_bin:
        text += f" → AI suggests Bin {decision.ai_suggested_bin}, sent to Bin 3 (review bin)"
    return "Why: " + text


def encode_png(image):
    ok, buffer = cv2.imencode(".png", image)
    return base64.b64encode(buffer.tobytes()).decode("ascii") if ok else None


# ----------------------------------------------------------------- batches
class BatchIn(BaseModel):
    batch_id: str
    crop: str


@app.post("/api/batches")
def api_create_batch(body: BatchIn):
    try:
        batch = create_batch(body.batch_id, body.crop.lower())
    except ValueError as error:
        raise HTTPException(400, str(error))
    if any(b["batch_id"] == batch["batch_id"] for b in load_batches()):
        raise HTTPException(409, f"Batch ID '{batch['batch_id']}' already exists.")
    save_batch(batch)
    return batch


@app.get("/api/batches")
def api_list_batches():
    """Newest first, with how many fruits were inspected in each batch."""
    counts = {}
    for record in load_inspection_records():
        counts[record.get("batch_id")] = counts.get(record.get("batch_id"), 0) + 1
    rows = [dict(b, inspected=counts.get(b["batch_id"], 0)) for b in load_batches()]
    return list(reversed(rows))


# -------------------------------------------------------------- inspection
@app.post("/api/inspect")
async def api_inspect(
    file: UploadFile = File(...),
    batch_id: str = Form(...),
    mm_per_pixel: str = Form(""),
):
    batch = next((b for b in load_batches() if b["batch_id"] == batch_id.strip()), None)
    if batch is None:
        raise HTTPException(404, "Unknown batch. Create the batch first.")
    crop = batch["crop"]

    data = await file.read()
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Could not decode the image. Use JPG or PNG.")

    scale = 1.0
    height, width = image.shape[:2]
    if max(height, width) > MAX_SIDE:
        scale = MAX_SIDE / float(max(height, width))
        image = cv2.resize(
            image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA
        )

    config = routing_module._load_config()
    vision_result = inspect_image(image=image, crop=crop)
    apply_manual_scale(vision_result, mm_per_pixel, scale)
    drop_irrelevant_calibration_reason(vision_result, config)
    decision = route(vision_result)

    record = create_inspection_record(
        batch_id=batch["batch_id"], vision_result=vision_result, decision=decision
    )
    record_index = len(load_inspection_records())  # row number this record will get
    save_inspection_record(record)
    save_inspection_images(record_index, image, vision_result.overlay)

    return inspection_payload(crop, vision_result, decision, config)


def inspection_payload(crop, vision_result, decision, config):
    """The JSON the page needs; shared by real inspections and built-in samples."""
    overlay = vision_result.overlay if vision_result.overlay is not None else vision_result.mask
    return {
        "crop": crop,
        "fruit_found": bool(vision_result.fruit_found),
        "defect_pct": _num(vision_result.defect_pct),
        "size_mm": _num(vision_result.size_mm),
        "segmentation_quality": vision_result.segmentation_quality,
        "blur_value": _num(vision_result.blur_value),
        "brightness_value": _num(vision_result.brightness_value),
        "ai_suggested_bin": decision.ai_suggested_bin,
        "final_bin": decision.final_bin,
        "review_status": decision.review_status,
        "reason_codes": list(decision.review_reasons),
        "reasons": _labels(decision.review_reasons),
        "trace": explain(vision_result, decision, config),
        "explanation": explain_decision(vision_result, decision, config),
        "overlay": encode_png(overlay) if overlay is not None else None,
    }


# ----------------------------------------------------------- built-in samples
# kind -> (mm per pixel typed in for the sample, or "" for "no calibration")
SAMPLES = {"a": "0.17", "b": "", "c": "0.17"}


@app.post("/api/sample/{kind}")
def api_sample(kind: str):
    """Render a realistic synthetic tomato and run it through the REAL pipeline.

    Nothing is saved: samples never touch the CSV files, review queue or batches.
    """
    kind = kind.lower()
    if kind not in SAMPLES:
        raise HTTPException(404, "Unknown sample.")
    image = render_sample(kind)
    config = routing_module._load_config()
    vision_result = inspect_image(image=image, crop="tomato")
    apply_manual_scale(vision_result, SAMPLES[kind], 1.0)
    drop_irrelevant_calibration_reason(vision_result, config)
    decision = route(vision_result)
    payload = inspection_payload("tomato", vision_result, decision, config)
    payload["original"] = encode_png(image)
    payload["sample"] = True
    return payload


# ------------------------------------------------------------ fruit images
def save_inspection_images(index, original, overlay):
    """Keep the photo of every fruit so a reviewer can SEE it (not just a number).

    Files are named after the CSV row index, which is the same number the
    review queue already uses (data/images/12.jpg, data/images/12_overlay.jpg).
    """
    try:
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(IMAGE_DIR / f"{index}.jpg"), original, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if overlay is not None:
            cv2.imwrite(str(IMAGE_DIR / f"{index}_overlay.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])
    except Exception:
        pass  # never fail an inspection just because the picture could not be saved


@app.get("/api/image/{index}")
def api_image(index: int, kind: str = "original"):
    name = f"{index}_overlay.jpg" if kind == "overlay" else f"{index}.jpg"
    path = IMAGE_DIR / name
    if index < 0 or not path.exists():
        raise HTTPException(404, "No image stored for this fruit.")
    return FileResponse(path, media_type="image/jpeg")


# ----------------------------------------------------- results and review
def _result_row(index, record):
    return {
        "index": index,
        "batch_id": record.get("batch_id"),
        "crop": record.get("crop"),
        "defect_pct": _num(record.get("defect_pct")),
        "size_mm": _num(record.get("size_mm")),
        "ai_bin": _int(record.get("ai_suggested_bin")),
        "final_bin": _int(record.get("final_bin")),
        "review_status": record.get("review_status"),
        "reasons": _labels(_codes(record.get("review_reasons"))),
    }


@app.get("/api/results")
def api_results():
    rows = [_result_row(i, r) for i, r in enumerate(load_inspection_records())]
    return list(reversed(rows))  # newest first


@app.get("/api/review")
def api_review_queue():
    return [
        _result_row(i, r)
        for i, r in enumerate(load_inspection_records())
        if r.get("review_status") == "review_pending"
    ]


class ReviewIn(BaseModel):
    reviewer_name: str
    human_bin: int  # 1, 2 or 4: Bin 3 is the review bin itself


@app.post("/api/review/{index}")
def api_review(index: int, body: ReviewIn):
    try:
        save_human_review(index, body.reviewer_name, body.human_bin)
    except IndexError as error:
        raise HTTPException(404, str(error))
    except ValueError as error:
        raise HTTPException(400, str(error))
    return {"ok": True}


@app.get("/api/dashboard")
def api_dashboard():
    records = load_inspection_records()
    # Bin 3 is the review bin: every fruit that was sent to a person (still
    # waiting or already decided) is counted there. Bins 1, 2 and 4 count the
    # fruit the rules accepted on their own, so the four bins add up to the total.
    bins = {1: 0, 2: 0, 3: 0, 4: 0}
    pending = 0
    per_batch = {}
    batch_stats = {}  # the same counts, but for one batch only (shown when a batch bar is clicked)
    crops = {b["batch_id"]: b["crop"] for b in load_batches()}
    for r in records:
        bid = r.get("batch_id")
        per_batch[bid] = per_batch.get(bid, 0) + 1
        mine = batch_stats.setdefault(
            bid, {"crop": crops.get(bid) or r.get("crop"), "total": 0, "b1": 0, "b2": 0, "b3": 0, "b4": 0, "pend": 0}
        )
        mine["total"] += 1
        status = r.get("review_status")
        if status == "review_pending":
            pending += 1
            bins[3] += 1
            mine["pend"] += 1
            mine["b3"] += 1
        elif status == "reviewed":
            bins[3] += 1
            mine["b3"] += 1
        elif _int(r.get("final_bin")) in bins:
            n = _int(r.get("final_bin"))
            bins[n] += 1
            mine[f"b{n}"] += 1
    peak = max(per_batch.values(), default=1)
    recent = []
    for i, r in list(enumerate(records))[-5:][::-1]:
        if r.get("review_status") == "review_pending":
            text, color = f"{r['batch_id']} · fruit #{i + 1} sent to Bin 3 (review)", "--rev"
        else:
            n = _int(r.get("final_bin"))
            text, color = f"{r['batch_id']} · fruit #{i + 1} routed to Bin {n}", f"--b{n}"
        recent.append({"text": text, "color": color})
    return {
        "total": len(records),
        "b1": bins[1], "b2": bins[2], "b3": bins[3], "b4": bins[4],
        "pend": pending,
        "batches": [[k, round(100 * v / peak), batch_stats[k]] for k, v in list(per_batch.items())[-5:]],
        "recent": recent,
    }


@app.get("/api/health")
def api_health():
    return {"status": "ok"}


# --------------------------------------------------------------- frontend
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")