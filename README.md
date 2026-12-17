# AuraInspect AI

**Uncertainty-aware fruit quality inspection, grading and batch sorting from a single photograph.**

AuraInspect AI grades **tomato** and **guava** by measuring visible defect percentage and physical size (in millimetres), then routes each fruit to a bin using transparent rules. When the system is not confident, it does not guess. It sends the fruit to a human review bin and records why.

---

## Why AuraInspect AI

Manual grading is slow, subjective and leaves no record. Most machine-vision graders assign a grade to *every* image, measure only one property, and report size in pixels. AuraInspect AI addresses these gaps:

| Problem | Our approach |
|---|---|
| Forced grades on poor images | Quality gate and a dedicated **review bin** for uncertain fruit |
| Single-property grading | **Defect first, size second** in one rule set |
| Size in pixels | **Size in mm** from a minimum-area rectangle and a calibrated scale |
| Black-box decisions | Every decision stores its **measurements and reasons** |
| Heavy hardware needs | Runs on a **laptop, no GPU**, with an ordinary camera or phone |

---

## Project Status

| Component | Status |
|---|---|
| Tomato pipeline (quality gate, segmentation, defect, size, routing) | ✅ Complete |
| Guava module (segmentation, U-Net defect, size cut-offs) | ✅ Complete |
| Review workflow, records and web interface | ✅ Complete |
| Conveyor, imaging station, controller and sorting bins | ✅ Built |
| Software ↔ hardware integration | 🚧 In progress |

---

## How It Works

```mermaid
flowchart LR
    A[Photo + mm/pixel scale] --> B[Quality Gate]
    B --> C[Segmentation<br/>IS-Net]
    C --> D[Defect Estimation<br/>U-Net]
    D --> E[Size Measurement<br/>Min-area rectangle]
    E --> F[Rule-Based Router]
    F --> G1[Bin 1: Large]
    F --> G2[Bin 2: Medium]
    F --> G3[Bin 3: Review]
    F --> G4[Bin 4: Defective]
```

1. **Quality gate:** checks sharpness (variance of Laplacian) and brightness.
2. **Segmentation:** IS-Net (via `rembg`) isolates the fruit; guava also gets stem and leaf removal.
3. **Defect estimation:** a trained U-Net with test-time augmentation and hysteresis filtering gives defect %. Tomato adds an HSV/LAB colour cross-check.
4. **Size measurement:** minimum-area rectangle × calibrated mm-per-pixel scale.
5. **Routing:** defect is checked first, then size. Any doubt sends the fruit to review.
6. **Record:** the measurements, reasons, AI suggestion and final decision are all stored.

### Review triggers (Bin 3)

Blurred or dark image · fruit not found · missing calibration · defect near the limit · size below minimum · model disagreement (tomato)

---

## Grading Rules

| Parameter | Tomato | Guava |
|---|---|---|
| Defect limit (above → **Bin 4**) | 5 % | 3 % |
| Review margin around limit | ± 0.5 pt | ± 0.5 pt |
| **Bin 1** (large) | ≥ 60 mm | ≥ 66 mm |
| **Bin 2** (medium) | 40 to < 60 mm | 30 to < 66 mm |
| **Bin 3** (review, too small) | < 40 mm | < 30 mm |

Limits are project settings stored in YAML configuration files and can be changed without touching the code.

---

## Features

- Web interface: batches, inspection, results, review queue and dashboard
- REST API built with FastAPI
- Explainable output: measured values, overlay and reasons for every decision
- Full audit trail: AI suggestion and reviewer's final bin are both saved
- Fallback to the colour method if the defect model is unavailable
- Local-only processing for privacy
- Fruit-level train/validation/held-out split protocol for honest evaluation

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Vision | OpenCV, NumPy, Pillow |
| Deep learning | PyTorch, segmentation-models-pytorch, rembg (IS-Net), ONNX Runtime |
| Data and config | CSV records, YAML, pandas |
| Testing | pytest |

---

## Getting Started

### Requirements

- Python 3.11
- 8 GB RAM (no GPU needed)
- Internet connection once, to download IS-Net weights

### Installation

```bash
git clone https://github.com/sanjitharamya/AuraInspectAI_updated.git
cd AuraInspectAI_updated
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Run

```bash
uvicorn api:app --reload
```

Open `http://localhost:8000` in your browser.

### Imaging setup

| Item | Requirement |
|---|---|
| Camera | Fixed height on a stand or tripod |
| Background | Plain white, unmarked |
| Lighting | Diffuse, no glare or hard shadows |
| Calibration | Photograph an object of known size once to obtain mm per pixel |

---

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` / `POST` | `/api/batches` | List or create batches |
| `POST` | `/api/inspect` | Inspect a fruit photograph |
| `GET` | `/api/results` | View inspection results |
| `GET` | `/api/review` | View the review queue |
| `POST` | `/api/review/{index}` | Submit a reviewer's final bin |
| `GET` | `/api/dashboard` | Dashboard summary |
| `GET` | `/api/health` | Service health check |

---

## Project Structure

```
├── api.py                 # REST service
├── static/                # Web pages
├── core/
│   ├── quality.py         # Sharpness and brightness gate
│   ├── size_measurement.py
│   ├── routing.py         # Bin decision rules
│   ├── storage.py         # Records and review
│   └── batch.py
├── vision/
│   ├── segmentation.py
│   ├── guava_segmentation.py
│   ├── defect_model.py    # Tomato U-Net
│   └── guava_defect.py    # Guava U-Net
└── tests/
```

---

## Acknowledgements

Built on [U-Net](https://arxiv.org/abs/1505.04597), [IS-Net](https://arxiv.org/abs/2203.03041), [rembg](https://github.com/danielgatis/rembg), [segmentation-models-pytorch](https://github.com/qubvel/segmentation_models.pytorch), PyTorch, OpenCV and FastAPI.
