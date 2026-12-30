"""CLI: video -> tracks.csv + annotated video + top-down trajectory plot + summary.json.

python -m vision.track.run                               # uses configs/track.yaml
python -m vision.track.run --duration 10 --no-video      # quick run
python -m vision.track.run --weights runs/detect/safefloor_v1/weights/best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2

from core.config import PROJECT_ROOT, get_settings, load_yaml
from core.logging import setup_logging
from core.power import use_full_speed
from vision.detect.evaluate import resolve_device
from vision.geometry.homography import FloorMap, GroundPlane, camera_floor_position
from vision.io.video import VideoReader, is_stream, safe_name
from vision.track.detector import UltralyticsDetector
from vision.track.kinematics import KinematicsEstimator
from vision.track.occlusion import OcclusionConfig, OcclusionGuard
from vision.track.pipeline import TrackingPipeline, TrackRecord
from vision.track.visualize import FrameAnnotator, MiniMap, overlay, plot_trajectories

logger = logging.getLogger("track")


def _data_path(p: str, data_root: Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else data_root / path


def _project_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def build_ground_plane(cal: dict[str, Any], data_root: Path) -> GroundPlane:
    kind = cal.get("type", "nvidia")
    if kind == "nvidia":
        return GroundPlane.from_nvidia_calibration(
            _data_path(cal["file"], data_root), cal["camera_id"]
        )
    if kind == "points":
        return GroundPlane.from_correspondences(cal["image_points"], cal["world_points"])
    raise ValueError(f"Unknown calibration type: {kind}")


def build_detector(cfg: dict[str, Any]) -> UltralyticsDetector:
    """From configs/track.yaml. Raises FileNotFoundError without trained weights."""
    det_cfg = cfg["detector"]
    weights = det_cfg["weights"]
    if len(Path(weights).parts) > 1:  # a path, not a bare Ultralytics model name
        weights = str(_project_path(weights))
        if not Path(weights).exists():
            raise FileNotFoundError(f"Weights not found: {weights}")
    return UltralyticsDetector(
        weights,
        det_cfg["class_map"],
        [c.lower() for c in cfg["target_classes"]],
        conf=det_cfg["conf"],
        imgsz=det_cfg["imgsz"],
        device=resolve_device(det_cfg["device"]),
    )


def build_pipeline(
    cfg: dict[str, Any],
    detector: UltralyticsDetector,
    plane: GroundPlane,
    bounds: Sequence[float] | None,
    fps: float,
) -> TrackingPipeline:
    """A fresh tracker for one video or camera connection; fps = pictures processed per second."""
    from trackers import ByteTrackTracker

    occ = cfg.get("occlusion") or {}
    guard = (
        OcclusionGuard(OcclusionConfig(**{**occ, "classes": tuple(occ.get("classes", ()))}))
        if occ
        else None
    )
    return TrackingPipeline(
        detector,
        ByteTrackTracker(frame_rate=fps, **cfg["tracker"]),
        plane,
        KinematicsEstimator(**cfg["kinematics"]),
        detector.class_names,
        floor_bounds_m=tuple(bounds) if bounds else None,
        pixel_std=tuple(cfg.get("pixel_std", (5.0, 10.0))),
        occlusion=guard,
    )


def summarize(records: list[TrackRecord], min_duration_s: float) -> dict[str, Any]:
    """Per-class counts and speed statistics over tracks that lasted long enough."""
    tracks: dict[int, list[TrackRecord]] = defaultdict(list)
    for r in records:
        tracks[r.track_id].append(r)
    out: dict[str, Any] = {}
    for cls in sorted({r.cls for r in records}):
        long_tracks = [
            rs
            for rs in tracks.values()
            if rs[0].cls == cls and rs[-1].t - rs[0].t >= min_duration_s
        ]
        moving = [r.speed for rs in long_tracks for r in rs if r.speed >= 0.15]
        out[cls] = {
            "tracks": len(long_tracks),
            "median_moving_speed_mps": round(statistics.median(moving), 2) if moving else None,
            "p95_speed_mps": round(sorted(moving)[int(0.95 * (len(moving) - 1))], 2)
            if moving
            else None,
            "median_track_duration_s": round(
                statistics.median([rs[-1].t - rs[0].t for rs in long_tracks]), 1
            )
            if long_tracks
            else None,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track people/forklifts and map them to meters.")
    parser.add_argument("--config", default="configs/track.yaml")
    parser.add_argument("--source", help="Override video path / RTSP URL")
    parser.add_argument("--weights", help="Override detector weights")
    parser.add_argument("--start", type=float, help="Start second")
    parser.add_argument("--duration", type=float, help="Seconds to process")
    parser.add_argument("--stride", type=int, help="Process every N-th frame")
    parser.add_argument("--no-video", action="store_true", help="Skip annotated video")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level)
    use_full_speed()
    cfg = load_yaml(args.config)
    data_root = settings.data_path
    stride = int(args.stride or cfg.get("stride", 1))

    source_cfg = args.source or cfg["source"]
    source = source_cfg if is_stream(source_cfg) else str(_data_path(source_cfg, data_root))
    if args.weights:
        cfg["detector"]["weights"] = args.weights
        if "safefloor" in args.weights or args.weights.endswith("best.pt"):
            cfg["detector"]["class_map"] = {c: c for c in cfg["target_classes"]}
    det_cfg = cfg["detector"]
    try:
        detector = build_detector(cfg)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    classes = detector.class_names
    cal = cfg["calibration"]
    plane = build_ground_plane(cal, data_root)
    floor_map = None
    camera_xy = None
    if cal.get("type") == "nvidia" and cal.get("floor_map"):
        cal_file = _data_path(cal["file"], data_root)
        floor_map = FloorMap.from_nvidia_calibration(
            cal_file, cal["camera_id"], _data_path(cal["floor_map"], data_root)
        )
        sensor = next(
            s for s in json.loads(cal_file.read_text())["sensors"] if s["id"] == cal["camera_id"]
        )
        c = camera_floor_position(sensor["extrinsicMatrix"])
        camera_xy = (float(c[0]), float(c[1]))

    out_dir = _project_path(cfg["output"]["dir"]) / Path(source_cfg).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    min_dur = float(cfg["output"].get("min_track_duration_s", 1.0))

    records: list[TrackRecord] = []
    writer = None
    t_start = time.perf_counter()
    with VideoReader(source) as reader:
        info = reader.info
        bounds = cal.get("floor_bounds_m")
        pipeline = build_pipeline(cfg, detector, plane, bounds, info.fps / stride)
        start_s = args.start if args.start is not None else float(cfg.get("start_s", 0))
        duration = args.duration if args.duration is not None else cfg.get("duration_s")
        max_frames = None if duration is None else math.ceil(duration * info.fps / stride)

        annotator = FrameAnnotator(classes)
        minimap = (
            MiniMap(floor_map, crop_bounds_m=tuple(bounds) if bounds else None)
            if (floor_map and cfg["output"].get("minimap", True))
            else None
        )
        if cfg["output"].get("video", True) and not args.no_video:
            writer = cv2.VideoWriter(
                str(out_dir / "annotated.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                info.fps / stride,
                (info.width, info.height),
            )
        n = 0
        try:
            for frame in reader.frames(
                stride=stride, max_frames=max_frames, start=int(start_s * info.fps)
            ):
                dets, recs = pipeline.process(frame)
                records.extend(recs)
                if writer is not None:
                    img = annotator(frame.image, dets, recs)
                    if minimap is not None:
                        img = overlay(img, minimap.render(recs))
                    writer.write(img)
                n += 1
                if n % 100 == 0:
                    logger.info(
                        "frame %d | t=%.1fs | %d active tracks",
                        frame.index,
                        frame.timestamp_s,
                        len(recs),
                    )
        finally:
            if writer is not None:
                writer.release()
    elapsed = time.perf_counter() - t_start

    with (out_dir / "tracks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TrackRecord.field_names())
        w.writeheader()
        w.writerows(r.to_row() for r in records)
    n_plotted = plot_trajectories(
        records,
        out_dir / "trajectories.png",
        floor_map=floor_map,
        camera_xy=camera_xy,
        min_duration_s=min_dur,
        title=Path(source_cfg).stem,
    )
    summary = {
        "source": safe_name(source_cfg),
        "weights": det_cfg["weights"],
        "frames": n,
        "video_seconds": round(n * stride / info.fps, 1),
        "stride": stride,
        "processing_fps": round(n / elapsed, 2),
        "track_records": len(records),
        "tracks_plotted": n_plotted,
        "dropped_detections": pipeline.dropped,
        "rejected_position_jumps": pipeline.kin.rejected_total,
        "occluded_boxes_corrected": pipeline.occlusion.corrected_total if pipeline.occlusion else 0,
        "per_class": summarize(records, min_dur),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Summary: %s", json.dumps(summary))
    logger.info("Outputs in %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
