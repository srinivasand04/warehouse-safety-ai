"""Export the detector to ONNX and measure what it costs in speed and agreement.

    python -m vision.detect.export                  # export at 640, 480, 416, 320, then benchmark
    python -m vision.detect.export --skip-export    # benchmark the files exported before

ONNX is a framework-neutral model file; ONNX Runtime runs the same network without PyTorch.
OpenVINO was tried too: twice as slow as ONNX Runtime on the i5-1335U used here, so it was dropped.

The benchmark times the full detector call (resize + network + NMS) on real frames, one model at
a time: alternating them lets the idle runtime's threads slow the other one down. "Agreement" =
share of the PyTorch boxes that the exported model finds too (same class, IoU >= 0.5): a fast
export that sees less is no win.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from core.config import PROJECT_ROOT, get_settings, load_yaml
from core.logging import setup_logging
from core.power import use_full_speed
from core.tracking import log_run

logger = logging.getLogger("detect.export")

WARMUP = 3


def exported_path(weights: Path, imgsz: int) -> Path:
    """best.pt -> best_640.onnx (one file per input size)."""
    return weights.with_name(f"{weights.stem}_{imgsz}.onnx")


def export(weights: Path, imgsz: int) -> Path:
    from ultralytics import YOLO

    out = Path(YOLO(str(weights)).export(format="onnx", imgsz=imgsz, dynamic=False, verbose=False))
    return out.replace(exported_path(weights, imgsz))


def on_battery() -> bool | None:
    """True = unplugged. Laptops then slow the CPU down, so FPS numbers are not comparable."""
    battery = psutil.sensors_battery()
    return None if battery is None else not battery.power_plugged


def sample_images(source: Path, n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(source))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    images = []
    for i in np.linspace(0, max(total - 1, 0), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, img = cap.read()
        if ok:
            images.append(img)
    cap.release()
    if not images:
        raise FileNotFoundError(f"no frames in {source}")
    return images


def agreement(ref: list[tuple[int, np.ndarray]], got: list[tuple[int, np.ndarray]]) -> int:
    """How many reference boxes have a match (same class, IoU >= 0.5); each match used once."""
    left = list(got)
    hits = 0
    for cls, box in ref:
        best, best_iou = None, 0.5
        for j, (c, b) in enumerate(left):
            if c == cls and (iou := _iou(box, b)) >= best_iou:
                best, best_iou = j, iou
        if best is not None:
            left.pop(best)
            hits += 1
    return hits


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return float(w * h / (area - w * h))


def benchmark(
    models: dict[str, tuple[Path, int]], images: list[np.ndarray], conf: float
) -> dict[str, dict[str, float]]:
    """models: name -> (file, imgsz); the first one is the reference for `agreement`."""
    from ultralytics import YOLO

    nets = {name: (YOLO(str(path), task="detect"), size) for name, (path, size) in models.items()}
    times: dict[str, list[float]] = {k: [] for k in nets}
    found: dict[str, list[list[tuple[int, np.ndarray]]]] = {k: [] for k in nets}
    for name, (net, size) in nets.items():
        for i, img in enumerate([images[0]] * WARMUP + images):
            t0 = time.perf_counter()
            r = net.predict(img, imgsz=size, conf=conf, device="cpu", verbose=False)[0]
            took = time.perf_counter() - t0
            if i >= WARMUP:
                times[name].append(took)
                boxes = zip(r.boxes.cls.cpu().numpy(), r.boxes.xyxy.cpu().numpy(), strict=True)
                found[name].append([(int(c), b) for c, b in boxes])
    ref = found[next(iter(nets))]
    n_ref = max(1, sum(len(f) for f in ref))
    return {
        name: {
            "fps": round(1 / float(np.median(times[name])), 1),
            "ms_median": round(1000 * float(np.median(times[name])), 1),
            "ms_p95": round(1000 * float(np.percentile(times[name], 95)), 1),
            "agreement": round(
                sum(agreement(a, b) for a, b in zip(ref, found[name], strict=True)) / n_ref, 3
            ),
        }
        for name in nets
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the detector and benchmark it on CPU")
    parser.add_argument("--track-config", default="configs/track.yaml")
    parser.add_argument("--imgsz", nargs="+", type=int, default=[640, 480, 416, 320])
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--skip-export", action="store_true", help="use files exported before")
    parser.add_argument("--target-fps", type=float, default=15.0)
    args = parser.parse_args(argv)
    settings = get_settings()
    setup_logging(settings.log_level)
    use_full_speed()
    cfg = load_yaml(args.track_config)
    weights = PROJECT_ROOT / cfg["detector"]["weights"]
    if not weights.exists():
        logger.error("%s not found (train the detector first)", weights)
        return 1

    models: dict[str, tuple[Path, int]] = {"pytorch-640": (weights, 640)}
    for size in args.imgsz:
        path = exported_path(weights, size)
        if not args.skip_export or not path.exists():
            path = export(weights, size)
        models[f"onnx-{size}"] = (path, size)
    source = Path(cfg["source"])
    images = sample_images(
        source if source.is_absolute() else settings.data_path / source, args.frames
    )
    res = benchmark(models, images, conf=0.4)
    for name, r in res.items():
        logger.info(
            "%-14s %5.1f FPS  median %6.1f ms  p95 %6.1f ms  agreement %.1f%%  %s",
            name, r["fps"], r["ms_median"], r["ms_p95"], 100 * r["agreement"],
            "PASS" if r["fps"] >= args.target_fps else "below target",
        )  # fmt: skip
    battery = on_battery()
    if battery:
        logger.warning("Running on battery: the CPU is slowed down. Plug in and run again.")
    report: dict[str, Any] = {
        "frames": len(images),
        "target_fps": args.target_fps,
        "on_battery": battery,
        "models": res,
    }
    out = weights.parent.parent / "benchmark.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log_run(
        "edge-benchmark",
        params={"weights": str(cfg["detector"]["weights"]), "frames": len(images)},
        metrics={f"{k}/{m}": v for k, r in res.items() for m, v in r.items()},
        artifacts=[out],
    )
    logger.info("Saved %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
