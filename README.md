# Warehouse SafetyAI (safefloor-ai)

Computer-vision system that **predicts collisions between workers and forklifts** in warehouse
CCTV video and raises alerts *before* they happen.

## Architecture

```mermaid
flowchart LR
    cam["CCTV video"] --> det["Detect<br/>YOLO11s (person, forklift)"]
    det --> trk["Track<br/>ByteTrack + occlusion guard"]
    trk --> floor["Floor map<br/>homography + Kalman"]
    floor --> rules["Risk rules<br/>TTC + danger zones"]
    floor --> fc["Forecast<br/>GAT + GRU, next 3 s"]
    rules --> kafka[("Kafka")]
    fc --> kafka
    kafka --> api["FastAPI"]
    api --> pg[("PostgreSQL")]
    api -- WebSocket --> web["React live map"]
    pg --> graf["Grafana"]
```

## Results

| Part | Target | Result |
|---|---|---|
| Detector v4, unseen warehouse | mAP50 ≥ 0.80 | **0.913** (person 0.85, forklift 0.98) |
| Forecast, people, next 3 s | beat constant velocity | ADE **0.50 m** vs 0.65 (22% better), FDE **1.09 m** vs 1.34 (18% better) |
| Detector speed, laptop CPU | ≥ 15 FPS | **16.4 FPS** (ONNX, 416 px), finding 94% of the boxes the full model finds |
| False collision alerts, 20 s real clip | 0 | **0** (11 before the occlusion guard) |
| Early warning, simulated near-miss | before the rules | about **1 s** earlier |

**Limits.** The camera data is NVIDIA's synthetic warehouse, and its forklifts are parked. So detection
and tracking of a *moving* forklift and forecasting of forklifts are untested, and the collision demo
is a simulated scenario. The test set is one warehouse.

## Try it

Needs Docker Desktop, the `.venv` from the quickstart and a filled-in `.env`.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 up       # Postgres, Kafka, API, dashboard, Grafana
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 sim      # simulated near-miss, one of 10 test scenarios
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 check    # all 10 scenarios, PASS / FAIL
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 camera   # real camera clip (needs Step 2 output)
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 test     # every automated test
```

**Which video does it run on, and how early does it warn?**

- The detector learned from real warehouse **photos** (Roboflow) and computer-made warehouse
  **video** (NVIDIA). The demo camera is in a warehouse that was kept out of the training. It has not
  been tested on video from a real CCTV camera yet.
- It accepts any video file, or a camera address (`--source rtsp://...`). A new camera needs one
  setup step: at least four measured floor points, so that pixels become meters.
- The forecast looks 3 seconds ahead. In the five dangerous meetings of the simulated scenarios the
  first alert came 1.9 to 3.7 s before the closest point.
- "Near miss (video, staged)" is the demo clip with the forklift made to drive
  (`scripts/make_staged_video.py`), because no forklift moves in the original. Detection, tracking and
  forecast ran on the finished video: the alarm came **1.6 s** before the predicted collision. The
  person starts walking only 1.6 s before the alarm, so there was little to see earlier.
- **Live camera:** `demo.ps1 live` watches a camera and shows it on the dashboard, see
  [`docs/LIVE_CAMERA.md`](docs/LIVE_CAMERA.md). A laptop without a graphics card checks 6 to 9 pictures
  per second (small ONNX detector). At about 4 per second the staged near miss got no early warning, so
  below 5 the dashboard says that it is too slow.

**Alerts on your phone (Telegram): [`docs/ALERTS.md`](docs/ALERTS.md).**

**Test guide with all scenarios and expected results: [`docs/TESTING.md`](docs/TESTING.md).**

Dashboard: <http://localhost:8088>: choose a scenario and press **Play**. Grafana: <http://localhost:3001>. API docs: <http://localhost:8000/docs>.

![3D dashboard during the simulated near-miss](docs/dashboard-3d.jpg)

*Simulated scenario on the NVIDIA PhysicalAI-SmartSpaces floor map (CC BY 4.0). Dotted lines are the
3 s forecasts.*

## Repo layout

| Path         | Purpose                                         |
|--------------|-------------------------------------------------|
| `core/`      | Shared settings (`.env` + YAML) and logging     |
| `vision/`    | Video I/O, detection, tracking, homography      |
| `forecast/`  | Scene graph, GAT+GRU model, training, eval      |
| `risk/`      | TTC + zone rules                                |
| `api/`       | FastAPI + Kafka consumers/producers             |
| `notify/`    | Alert messages: supervisor, then manager        |
| `web/`       | React + TypeScript dashboard                    |
| `configs/`   | YAML configs for pipelines and experiments      |
| `infra/`     | Grafana provisioning                            |
| `scripts/`   | Demo runner, simulated scenario, data download  |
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
domain gap. v2-v4 below fix this step by step.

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

Run it on Kaggle with `notebooks/04_train_v4_kaggle.ipynb` (about 1.5 hours; it stops early).

**v4 result on Warehouse_001:** mAP50 **0.913** (target 0.80), person AP50 0.85, forklift AP50 **0.98**.
Tracking 30 s of Camera_0025:

| Detector | Forklift tracks (median length) | Person tracks (median length) |
|---|---|---|
| COCO stand-in | 12 (0.8 s) | 92 (5.1 s) |
| v3 | 3 (3.0 s) | 75 (7.5 s) |
| **v4** | **2 (29.9 s)**: exactly the two that are there | **70** (7.0 s) |

Read the forklift score with care: the test warehouse has only two forklifts and both are parked, and
the best epoch was the first one, so more training on this data does not help. Moving forklifts and
real (not simulated) CCTV are untested.

## Step 2: Tracking + floor map

```
frame → detector (YOLO) → ByteTrack IDs → foot point (box bottom-centre)
      → homography → floor position (m) → Kalman filter → speed (m/s), heading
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
camera with two forklifts among about 45 workers. Both forklifts stay parked in this clip.

```powershell
python -m vision.track.run --duration 20 --stride 2
```

Outputs in `outputs/track/Camera_0025/`: `tracks.csv` (one row per object per frame:
id, class, box, floor x/y in m, vx/vy, speed, heading), `annotated.mp4` (IDs, speeds,
trails, live mini-map), `trajectories.png` (top-down plot on the floor plan) and
`summary.json` (per-class track counts and speeds).

The detector is our v4 model. Without trained weights, use the COCO stand-in described in
`configs/track.yaml`.

**Occlusion guard** ([`vision/track/occlusion.py`](vision/track/occlusion.py)). When people walk in
front of a parked forklift, its box loses the wheels, the foot point jumps and the forklift seems to
drive at 1.7 m/s. If a box gets shorter while its top edge stays and its width does not shrink with it,
the base is hidden, and the last trusted height is used instead.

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
- **Operator filter**: the driver is a "person" inside a forklift box who also *moves with* it. The
  box alone is not enough: a worker standing in the forklift's path looks "inside" it too.
- **Debounce**: a hazard must last 0.3 s (gaps ≤ 0.3 s tolerated) to open an alert and
  be gone 1 s to close it.

```powershell
python -m vision.track.run --duration 20 --stride 2   # Step 2 -> tracks.csv
python -m risk.run                                    # Step 3 -> outputs/risk/Camera_0025/
```

Result on 20 s of Camera_0025: no alert. Both forklifts stay parked, and no tracked person enters the
dock lane. NVIDIA's ground truth shows one miss: somebody stands in the lane for the first 6 s at the
very edge of the picture, with only part of their body visible, and is never tracked. This camera sees
only a small part of the lane; watching it properly needs a second camera.
The simulated scenarios in the [test guide](docs/TESTING.md) show what the alerts look like.

> **Two corrections.** Earlier versions reported alerts on this clip, and both causes were ours:
> - Collisions with a forklift that "drives toward a group at 1.5 m/s". It was parked; people hiding
>   its wheels made it look like it moved. The occlusion guard fixed that.
> - Five people "in the dock lane". The floor plan had been placed upside down, so the lane was drawn
>   on the wrong part of the floor. Projecting the plan into the camera picture showed it.

To see collision alerts, use the simulated near-miss: `scripts/demo.ps1 sim`.

## Step 4: Trajectory forecast (GAT + GRU)

```
last 2 s of every person and forklift → GRU (own motion) → GAT (neighbours within 8 m)
      → correction added to the constant-velocity path → next 3 s → early warning
```

| Module | What it does |
|---|---|
| `forecast/prepare.py` | Streams NVIDIA ground truth and keeps only floor positions |
| `forecast/data.py` | Scenes and 2 s + 3 s training windows; also reads `tracks.csv` |
| `forecast/model.py` | The model, in plain PyTorch |
| `forecast/train.py` | Training, and the comparison with constant velocity |
| `forecast/predictor.py` | Online use: futures per track, early-warning alerts |
| `forecast/run.py` | CLI: warnings on a `tracks.csv` and how early they came |

```powershell
pip install -e ".[forecast]"
python -m forecast.prepare      # ~3.5 GB streamed, a few MB kept
python -m forecast.train        # about 20 min on a laptop CPU
python -m forecast.run --tracks outputs/track/Sim_NearMiss/tracks.csv
```

**Result on Warehouse_001**, never seen in training (error in meters; tracker-like noise added to the
input; baseline tuned on validation):

| | Constant velocity ADE / FDE | GAT+GRU ADE / FDE | Change |
|---|---|---|---|
| People | 0.647 / 1.339 | **0.504 / 1.094** | -22% / -18% |
| Moving people | 0.740 / 1.548 | **0.623 / 1.340** | -16% / -13% |
| Moving people, clean input | 0.660 / 1.438 | **0.587 / 1.293** | -11% / -10% |

ADE is the mean error over the 3 s, FDE the error at the end. Part of the gain is noise smoothing: with
perfect positions it shrinks to 11%. On Camera_0025 the forecast raises no false alarm; on the simulated
near-miss it warns about 1 s before the rules.

**Forklifts are not learned.** No forklift moves in any of the NVIDIA scenes used here, so there is
nothing to learn from. They follow constant velocity, and the network predicts people.

## Step 5: Streaming, API and dashboard

```
tracks.csv → api.replay (rules + forecast, in real time) → Kafka → FastAPI → PostgreSQL → Grafana
                                                                       └→ WebSocket → React
```

| Module | What it does |
|---|---|
| `api/events.py` | Message format: positions per frame, alert opened / escalated / closed |
| `api/replay.py` | Plays a saved run into Kafka as if the camera were live |
| `api/main.py` | REST (`/alerts`, `/stats`, `/cameras`, `/cameras/{id}/video`, `/health`) and `/ws/live` |
| `api/store.py`, `api/migrations/` | Alerts in PostgreSQL; a repeated event is stored once |
| `web/` | React + TypeScript: 3D view, 2D map, alert feed, history |
| `web/src/three/` | three.js scene: hall, workers, forklifts, threats, camera moves |
| `web/src/timeline.ts` | Pause, rewind and replay of the live stream in the browser |
| `infra/grafana/` | Incident dashboard, provisioned from files |

The 3D view uses the camera's real position and lens from the calibration file, so its "CCTV" view
shows the same picture as the real camera. A parked forklift's direction is unknown until it moves.

The containers bind to `127.0.0.1` and have no login: this is a local demo setup, not a production one.

## Step 6: Edge speed + MLOps

```powershell
pip install -e ".[mlops]"
python -m vision.detect.export                       # ONNX files and a CPU benchmark
mlflow ui --backend-store-uri sqlite:///mlflow.db    # training and benchmark runs, http://localhost:5000
```

i5-1335U laptop on battery, full detector call on real frames:

| Model | FPS | Boxes kept vs PyTorch 640 |
|---|---|---|
| PyTorch 640 | 7.6 | 100% |
| ONNX 640 | 7.3 | 99.5% |
| ONNX 480 | 11.6 | 93.5% |
| **ONNX 416** | **16.4** | 94.0% |
| ONNX 320 | 24.7 | 88.6% |

ONNX is not faster at the same size; the smaller input is what buys the speed. This is the detector
alone, not the whole pipeline, and tracking still uses PyTorch at 640 because it runs offline.
OpenVINO was twice as slow here and was dropped.

Windows slows background programs on battery (4x here), so the heavy commands opt out for themselves
([`core/power.py`](core/power.py)).

CI (`.github/workflows/ci.yml`) runs ruff, pytest, the dashboard tests and both Docker builds on every
pull request.

## Roadmap

- [x] **0. Setup:** repo, Docker Compose infra, sample video, video→frames smoke test
- [x] **1. Detect:** fine-tune YOLO on forklift/person data (target mAP50 ≥ 0.8)
- [x] **2. Track + floor map:** ByteTrack + homography, top-down trajectories
- [x] **3. Rule-based MVP:** TTC < 2 s alerts, danger zones, annotated demo video
- [x] **4. Forecast:** GAT+GRU, beat constant-velocity on ADE/FDE
- [x] **5. Streaming + dashboard:** Kafka, FastAPI WebSocket, React live map, Grafana
- [x] **6. Edge + MLOps:** ONNX, MLflow, CI, ≥ 15 FPS
- [x] **7. Ship:** diagram, metrics, demo GIF

## Data credits

- **NVIDIA PhysicalAI-SmartSpaces** (CC BY 4.0), synthetic multi-camera warehouse video with
  calibration: <https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces>. Please cite
  the papers listed on the dataset page (arXiv 2404.09432 and 2412.00692).
- Roboflow Universe detection datasets: see [`configs/detect_data.yaml`](configs/detect_data.yaml)
  for each source and its license.

## Rules of the repo

Never commit data, model weights or secrets. `.gitignore` blocks `data/`, `*.pt`, `*.onnx`,
videos and `.env`.
