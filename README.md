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

## Roadmap

- [x] **0. Setup:** repo, Docker Compose infra, sample video, video→frames smoke test
- [ ] **1. Detect:** fine-tune YOLO on forklift/person data (target mAP50 ≥ 0.8)
- [ ] **2. Track + floor map:** ByteTrack + homography, top-down trajectories
- [ ] **3. Rule-based MVP:** TTC < 2 s alerts, danger zones, annotated demo video
- [ ] **4. Forecast:** GAT+GRU, beat constant-velocity on ADE/FDE
- [ ] **5. Streaming + dashboard:** Kafka, FastAPI WebSocket, React live map, Grafana
- [ ] **6. Edge + MLOps:** ONNX, MLflow, CI, ≥ 15 FPS
- [ ] **7. Ship:** diagram, metrics, demo GIF

## Rules of the repo

Never commit data, model weights or secrets. `.gitignore` blocks `data/`, `*.pt`, `*.onnx`,
videos and `.env`.
