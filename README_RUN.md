# AuraInspect AI – run the website (frontend + backend)

## Run (3 commands, from this folder)
```bash
pip install -r requirements.txt -r requirements-api.txt
uvicorn api:app --reload
# open http://127.0.0.1:8000
```
The old Streamlit app still works: `streamlit run app.py`. Both use the same `core/`, `vision/`
code and the same CSV files in `data/`.

## What was added (api.py, static/, config/ and the files below)
| File | Purpose |
|---|---|
| `api.py` | FastAPI layer: batches, inspect, results, review queue, dashboard |
| `static/index.html` | The v10 website. Talks to `api.py`; opened as a plain file it falls back to an offline demo |
| `config/size_thresholds.yaml` | Size cut-offs for Bin 1 / Bin 2 (**placeholders – set real values**) |
| `requirements-api.txt` | fastapi, uvicorn, python-multipart |

## How a photo flows
upload -> `/api/inspect` -> `inspect_image()` -> mm-per-pixel scale from the UI is applied ->
`route()` -> record saved to `data/inspection_results.csv` -> JSON + overlay image back to the page.

## Endpoints
`POST /api/batches` · `GET /api/batches` · `POST /api/inspect` · `GET /api/results` ·
`GET /api/review` · `POST /api/review/{index}` · `GET /api/dashboard` · `GET /api/health`

## Known limits (hand these to the team)
1. **Size** uses the mm-per-pixel typed in the UI. Replace with the A4 reference-square calibration
   (`core/reference_detection.py` + `calculate_pixels_per_mm`) inside `apply_manual_scale()` in `api.py`.
2. **Segmentation** now uses rembg (ISNet) in `vision/segmentation.py`, so it is no longer limited to a
   white A4 background. The first run downloads the ISNet model (internet needed once). The original quality
   gate is kept: fruit cut off by the frame, or several blobs, still goes to review as `segmentation_failure`.
3. **Defect %** now comes from the trained U-Net (`vision/defect_model.py`, weights in
   `models/defect_unet_best_20261008_174717.pth`). If the weights, torch or segmentation-models-pytorch are
   missing, or the model errors, it falls back to the old colour heuristic (`core/vision.py::calculate_defect_pct`).
   Tune `AURA_DEFECT_THRESHOLD` (default 0.5) on labelled photos. Set `AURA_DEFECT_MODEL=off` to force the heuristic.
4. **Guava** is not implemented; it always goes to Bin 3 (review bin).
5. Storage is CSV and review uses the row index. Move to SQLite when more than one person uses it.
6. Bin 4 does not wait for calibration. Routing is now: defect > 5% -> Bin 4; defect <= 5% -> Bin 1 / Bin 2 by size; anything uncertain -> Bin 3 (review bin), where a person picks Bin 1, 2 or 4.
