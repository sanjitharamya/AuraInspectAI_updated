# AuraInspect AI – run the website (frontend + backend)

## Run (3 commands, from this folder)
```bash
pip install -r requirements.txt -r requirements-api.txt
uvicorn api:app --reload
# open http://127.0.0.1:8000
```
The old Streamlit app still works: `streamlit run app.py`. Both use the same `core/`, `vision/`
code and the same CSV files in `data/`.

## What was added (nothing in core/ or vision/ was changed)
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
2. **Segmentation** is tuned for a white A4 background with the whole fruit inside the frame
   (`vision/segmentation.py`). Other backgrounds go to review as `segmentation_failure`.
3. **Defect %** (`core/vision.py::calculate_defect_pct`) is a heuristic: the green rule can count the
   calyx; tune it on labelled photos (`data/labels/master_labels.csv` is still empty).
4. **Guava** is not implemented; it always goes to Bin 3 (review bin).
5. Storage is CSV and review uses the row index. Move to SQLite when more than one person uses it.
6. Bin 4 does not wait for calibration. Routing is now: defect > 5% -> Bin 4; defect <= 5% -> Bin 1 / Bin 2 by size; anything uncertain -> Bin 3 (review bin), where a person picks Bin 1, 2 or 4.
