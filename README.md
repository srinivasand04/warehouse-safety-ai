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

**Result v1** (yolo11s, 60 epochs, T4): test mAP50 **0.788** (target 0.80), mAP50-95 0.499,
precision 0.82, recall 0.77; AP50 forklift 0.873, person 0.703. Validation mAP was still
rising at the last epoch.

**Known issue.** On the NVIDIA warehouse camera v1 finds forklifts but almost no people
(max person confidence 0.14-0.27 where COCO YOLO gives ~0.9). 69% of training images have
no labels, so likely unlabeled people were learned as background, plus a real-to-synthetic
domain gap. Until v2 fixes the data, Steps 2-3 use the COCO model as the detector.

### Step 1b: Fill in missing person labels (pseudo-labelling)

`vision/detect/relabel.py` runs a large COCO model (`yolo11x`, the "teacher") on every
image and compares its person boxes with the labels:

| Teacher box | Action |
|---|---|
| Overlaps a labelled person (IoU ≥ 0.4) | Nothing: already labelled |
| No label, confidence ≥ 0.5 | Added as a new person label |
| No label, confidence 0.25–0.5 | Greyed out in the image (YOLO has no "ignore" box); pixels inside any kept label are never touched |
| Below 0.25 or under 8 px | Ignored |

The output is a new dataset `data/processed/detect_v2/` (v1's data is untouched) with
`relabel_report.json`, which gives each source's missing-label rate, and `review/` images
(green = label, red = added, yellow = greyed out). Forklifts are not a COCO class, so
missing forklift labels can't be fixed this way. Settings: [`configs/relabel.yaml`](configs/relabel.yaml).

```powershell
python -m vision.detect.relabel --audit-only     # report only
python -m vision.detect.relabel                  # write detect_v2
python -m vision.detect.train --data processed/detect_v2/data.yaml --name safefloor_v2 --epochs 100
python -m vision.detect.evaluate runs/detect/safefloor_v1/weights/best.pt --data processed/detect_v2/data.yaml
```

In Colab, run the "Step 1b" cells of the notebook. The test split is relabelled too, so
compare v1 and v2 on the new test split, not on v1's numbers.

On Kaggle, use `notebooks/02_train_v2_kaggle.ipynb` with **Save & Run All (Commit)**. It runs
with the browser closed and keeps the run in the version's Output tab. If training stops,
`--resume` continues from `last.pt`.

### Step 1c: Add real warehouse frames (v3)

v2 passes the test (mAP50 0.86), but on the warehouse camera it misses forklifts half hidden
behind people. Its training photos rarely show that. NVIDIA PhysicalAI-SmartSpaces ships
`ground_truth.json` per scene with a visible 2D box for every object in every camera and frame,
so we can add warehouse frames with **real** labels:

| Split | Scenes | Why |
|---|---|---|
| train | Warehouse_000, 002, 003, 004 (4 cameras each) | learn the warehouse look and occlusions |
| val | Warehouse_005 | early stopping |
| test | Warehouse_001 (Camera_0025, Camera_0000) | a warehouse the model never saw, with our demo camera |

```bash
python -m vision.detect.smartspaces          # downloads ~5 GB, writes processed/smartspaces/
python -m vision.detect.train --data processed/smartspaces/data_v3.yaml --name safefloor_v3
```

`data_v3.yaml` trains on both the relabelled Roboflow data and the warehouse frames, and tests on
Warehouse_001 only. Robots, transporters and humanoid robots are left unlabelled (background).
Run it on Kaggle with `notebooks/03_train_v3_kaggle.ipynb`.

v3 result on Warehouse_001: person AP50 0.89, forklift AP50 0.23. On Camera_0025 it tracks people
best of all models, but finds fewer forklifts than the COCO stand-in, so tracking still uses COCO.
Cause: the warehouse train frames had 37k person boxes and only 300 forklift boxes.

### Step 1d: More forklift frames (v4)

`configs/smartspaces_v4.yaml` changes only the **train** sampling (val/test stay as in v3, so the
scores compare):

| Change | v3 | v4 |
|---|---|---|
| Training warehouses | 4 | 13 (000, 002-004, 006-014) |
| Cameras per warehouse | 4, spread evenly | 5 that see forklifts most (counted from ground truth) |
| Frames with a forklift | every 2 s | every 1.5 s |
| Frames without one | every 2 s | every 12 s |

```bash
python -m vision.detect.smartspaces --config configs/smartspaces_v4.yaml   # ~15 GB, freed as it goes
python -m vision.detect.train --data processed/smartspaces_v4/data_v4.yaml --name safefloor_v4
```

Run it on Kaggle with `notebooks/04_train_v4_kaggle.ipynb` (about 5 hours).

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

## Step 3: Rule-based risk engine (TTC + danger zones)

```
tracks.csv -> drop forklift drivers -> radius graph (person-forklift pairs)
           -> TTC / distance to an active forklift, people in danger zones
           -> debounced alerts -> alerts.json + demo video + timeline
```

| Module | What it does |
|---|---|
| `risk/graph.py` | Radius graph (k-d tree) with a k-nearest cap: only nearby pairs are checked |
| `risk/ttc.py` | Time-to-collision and closest approach for two moving discs |
| `risk/zones.py` | Floor-polygon danger zones, point-in-polygon by ray casting |
| `risk/engine.py` | `RiskEngine` (per-frame hazards) and `AlertManager` (open / escalate / close) |
| `risk/run.py` | CLI: alerts, `hazards.csv`, `demo.mp4`, `timeline.png`, `summary.json` |

Rules (all in `configs/risk.yaml`):

| Rule | WARNING | CRITICAL |
|---|---|---|
| TTC to an active forklift | < 2 s | < 1 s |
| Distance to an active forklift | < 3 m | < 1.8 m |
| Person in a danger zone | inside | inside while an active forklift is there too |

Noise handling learned from the real clip:
- **Active forklift** = mean speed over 0.5 s ≥ 0.5 m/s, held for 2 s after it stops
  (a forklift that brakes next to someone is a near-miss; a parked one is not, and a
  parked forklift's speed jitter does not count as moving).
- **Operator filter**: a "person" inside a forklift box in ≥ 80% of ≥ 15 frames is the
  driver. Until then people are treated as pedestrians (fail safe).
- **Debounce**: a hazard must last 0.3 s (gaps ≤ 0.3 s tolerated) to open an alert and
  be gone 1 s to close it.

```powershell
python -m vision.track.run --duration 20 --stride 2   # Step 2 -> tracks.csv
python -m risk.run                                    # Step 3 -> outputs/risk/Camera_0025/
```

Result on 20 s of Camera_0025 (COCO stand-in detector): 14 alerts, 5 CRITICAL. The
foreground forklift drives toward a group at 1.5 m/s and brakes 1.0 m from a worker
(TTC 0.7 s); a worker stays in the dock lane while a forklift operates there.

## Roadmap

- [x] **0. Setup:** repo, Docker Compose infra, sample video, video→frames smoke test
- [ ] **1. Detect:** fine-tune YOLO on forklift/person data (target mAP50 ≥ 0.8)
- [x] **2. Track + floor map:** ByteTrack + homography, top-down trajectories
- [x] **3. Rule-based MVP:** TTC < 2 s alerts, danger zones, annotated demo video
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
