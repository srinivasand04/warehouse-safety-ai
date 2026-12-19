# Warehouse SafetyAI (safefloor-ai)

Computer-vision system that **predicts collisions between workers and forklifts** in warehouse
CCTV video and raises alerts *before* they happen.

## Architecture

```
CCTV (RTSP / video)
  → Detect      YOLOv8 / RF-DETR: person, forklift, pallet
  → Track       ByteTrack persistent IDs
  → Floor map   homography: pixels → meters, speed, heading
  → Scene graph nodes = agents, edges = distance / relative velocity
  → Forecast    GAT + GRU, next 3 s of trajectories
  → Risk engine time-to-collision + danger zones
  → Alerts      Kafka → FastAPI → WebSocket → React live map; PostgreSQL incidents; Grafana
```

_(Architecture diagram added in Step 7.)_

## Repo layout

| Path         | Purpose                                         |
|--------------|-------------------------------------------------|
| `core/`      | Shared settings (`.env` + YAML) and logging     |
| `vision/`    | Video I/O, detection, tracking, homography      |
| `forecast/`  | Scene graph, GAT+GRU model, training, eval      |
| `risk/`      | TTC + zone rules                                |
| `api/`       | FastAPI + Kafka consumers/producers             |
| `web/`       | React + TypeScript dashboard                    |
| `configs/`   | YAML configs for pipelines and experiments      |
| `scripts/`   | One-off utilities (data download, etc.)         |
| `data/`      | `raw/`, `processed/` (gitignored)               |
| `notebooks/` | Experiments                                     |
| `tests/`     | pytest suite                                    |

## Quickstart (Windows / PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env        # then edit POSTGRES_PASSWORD
docker compose up -d               # Postgres, Kafka, Redis
docker compose ps                  # all three should be "healthy"
python scripts/download_sample_video.py --synthetic
python -m vision.extract_frames data/raw/videos/synthetic_crossing.mp4 --stride 5
pytest
```

To use real footage, paste a direct `.mp4` URL into `configs/data.yaml` and run
`python scripts/download_sample_video.py`, or pass `--url <link> --name clip.mp4`.

## Step 1: Detection (person, forklift)

**Data.** Three open Roboflow Universe datasets (~13.7k images) are merged by
`vision/detect/prepare_dataset.py` into `data/processed/detect/`. Classes are remapped to
one list and near-duplicate images are removed across splits, so no test image leaks
from train. Sources and licenses are in [`configs/detect_data.yaml`](configs/detect_data.yaml).

1. Create a free Roboflow account, copy your key (Settings → API Keys), and add
   `ROBOFLOW_API_KEY=...` to `.env`.
2. Install the vision packages and build the dataset:
   ```powershell
   pip install -e ".[vision]"
   python -m vision.detect.prepare_dataset
   ```
3. Train on a GPU with [`notebooks/01_train_detector_colab.ipynb`](notebooks/01_train_detector_colab.ipynb)
   (Colab/Kaggle T4). For a quick CPU-only check of the pipeline:
   ```powershell
   python -m vision.detect.train --epochs 1 --fraction 0.02 --imgsz 320 --model yolo11n.pt --name smoke
   ```
4. Evaluate and run on a video:
   ```powershell
   python -m vision.detect.evaluate runs/detect/safefloor_v1/weights/best.pt --split test
   python -m vision.detect.predict data/raw/videos/warehouse_sample.mp4
   ```

## Step 2: Tracking + floor map

```
frame → detector (YOLO) → ByteTrack IDs → foot point (box bottom-centre)
      → homography → floor position (m) → 1 s least-squares fit → speed (m/s), heading
```

| Module | Role |
|---|---|
| [`vision/geometry/homography.py`](vision/geometry/homography.py) | `GroundPlane` (pixels ↔ meters) from ≥ 4 measured floor points (RANSAC) or an NVIDIA calibration file; `FloorMap` for the top-down plan |
| [`vision/track/detector.py`](vision/track/detector.py) | Any Ultralytics model → our classes via a `class_map` |
| [`vision/track/pipeline.py`](vision/track/pipeline.py) | Detect → track → map → kinematics; emits one `TrackRecord` per object per frame |
| [`vision/track/kinematics.py`](vision/track/kinematics.py) | Smoothed position, velocity, speed, heading |
| [`vision/track/visualize.py`](vision/track/visualize.py) | Annotated frames, live mini-map inset, top-down trajectory plot |
| [`configs/track.yaml`](configs/track.yaml) | Video, detector, tracker, calibration, output settings |

The demo clip is `Camera_0025` from NVIDIA PhysicalAI-SmartSpaces `Warehouse_001`: a fixed
camera with a forklift moving among workers.

```powershell
python -m vision.track.run --duration 20 --stride 2
```

Outputs in `outputs/track/Camera_0025/`: `tracks.csv` (one row per object per frame:
id, class, box, floor x/y in m, vx/vy, speed, heading), `annotated.mp4` (IDs, speeds,
trails, live mini-map), `trajectories.png` (top-down plot on the floor plan) and
`summary.json` (per-class track counts and speeds).

Until the Step 1 detector is trained, a COCO model stands in (person → person,
truck/car → forklift). Switch with `--weights runs/detect/safefloor_v1/weights/best.pt`.

**Your own camera:** measure ≥ 4 floor points (tile corners, lane marks) in pixels and in
meters, and set `calibration.type: points` in `configs/track.yaml`.

## Roadmap

- [x] **0. Setup:** repo, Docker Compose infra, sample video, video→frames smoke test
- [ ] **1. Detect:** fine-tune YOLO on forklift/person data (target mAP50 ≥ 0.8)
- [x] **2. Track + floor map:** ByteTrack + homography, top-down trajectories
- [ ] **3. Rule-based MVP:** TTC < 2 s alerts, danger zones, annotated demo video
- [ ] **4. Forecast:** GAT+GRU, beat constant-velocity on ADE/FDE
- [ ] **5. Streaming + dashboard:** Kafka, FastAPI WebSocket, React live map, Grafana
- [ ] **6. Edge + MLOps:** ONNX, MLflow, CI, ≥ 15 FPS
- [ ] **7. Ship:** diagram, metrics, demo GIF

## Data credits

- **NVIDIA PhysicalAI-SmartSpaces** (CC BY 4.0), synthetic multi-camera warehouse video with
  calibration: <https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces>. Please cite
  the papers listed on the dataset page (arXiv 2404.09432 and 2412.00692).
- Roboflow Universe detection datasets: see [`configs/detect_data.yaml`](configs/detect_data.yaml)
  for each source and its license.

## Rules of the repo

Never commit data, model weights or secrets. `.gitignore` blocks `data/`, `*.pt`, `*.onnx`,
videos and `.env`.
