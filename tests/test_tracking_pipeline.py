"""Pipeline integration with a scripted fake detector (no model weights needed)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import supervision as sv
from trackers import ByteTrackTracker

from vision.geometry.homography import FloorMap, GroundPlane
from vision.io.video import Frame
from vision.track.detector import remap_classes
from vision.track.kinematics import KinematicsEstimator
from vision.track.pipeline import TrackingPipeline, TrackRecord, foot_points
from vision.track.visualize import FrameAnnotator, MiniMap, overlay, plot_trajectories

CLASSES = ["person", "forklift"]
FPS = 30.0
PX_PER_M = 50.0  # simple top-down "camera": 50 px = 1 m, image y grows with world y


class ScriptedDetector:
    """A person walking +x at 1.2 m/s and a parked forklift."""

    class_names = CLASSES

    def __call__(self, image: np.ndarray) -> sv.Detections:
        t = float(image[0, 0, 0]) / FPS  # frame index is smuggled in the first pixel
        px = 100 + 1.2 * t * PX_PER_M
        boxes = np.array([[px - 10, 200, px + 10, 260], [400, 150, 480, 260]], dtype=float)
        return sv.Detections(
            xyxy=boxes, confidence=np.array([0.9, 0.85]), class_id=np.array([0, 1])
        )


def _pipeline() -> TrackingPipeline:
    plane = GroundPlane(np.diag([PX_PER_M, PX_PER_M, 1.0]))  # world (m) -> pixels
    tracker = ByteTrackTracker(
        frame_rate=FPS, minimum_consecutive_frames=2, track_activation_threshold=0.5
    )
    return TrackingPipeline(ScriptedDetector(), tracker, plane, KinematicsEstimator(), CLASSES)


def _frame(i: int) -> Frame:
    img = np.zeros((360, 640, 3), np.uint8)
    img[0, 0, 0] = i
    return Frame(index=i, timestamp_s=i / FPS, image=img)


def _run(n: int = 60) -> tuple[TrackingPipeline, list[TrackRecord], list[sv.Detections]]:
    pipe = _pipeline()
    records, dets = [], []
    for i in range(n):
        d, r = pipe.process(_frame(i))
        records.extend(r)
        dets.append(d)
    return pipe, records, dets


def test_ids_are_stable_and_classes_kept() -> None:
    _, records, _ = _run()
    by_cls = {}
    for r in records:
        by_cls.setdefault(r.cls, set()).add(r.track_id)
    assert set(by_cls) == {"person", "forklift"}
    assert all(len(ids) == 1 for ids in by_cls.values()), by_cls  # no ID switches


def test_world_positions_and_speeds() -> None:
    _, records, _ = _run()
    person = [r for r in records if r.cls == "person"]
    fork = [r for r in records if r.cls == "forklift"]
    last = person[-1]
    assert last.speed == pytest.approx(1.2, abs=0.02)
    assert last.heading_deg == pytest.approx(0.0, abs=1.0)
    assert last.y_m == pytest.approx(260 / PX_PER_M)  # feet = box bottom
    assert fork[-1].speed == pytest.approx(0.0, abs=1e-6)
    assert fork[-1].x_m == pytest.approx(440 / PX_PER_M)


def test_unconfirmed_tracks_are_not_emitted() -> None:
    pipe = _pipeline()
    _, recs = pipe.process(_frame(0))
    assert recs == []  # minimum_consecutive_frames=2: nothing confirmed on frame 0


def test_record_rows_round_and_export(tmp_path: Path) -> None:
    _, records, _ = _run(20)
    out = tmp_path / "tracks.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TrackRecord.field_names())
        w.writeheader()
        w.writerows(r.to_row() for r in records)
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == len(records) and rows[0]["cls"] in CLASSES


def test_foot_points_are_bottom_centre() -> None:
    np.testing.assert_allclose(foot_points(np.array([[10, 20, 30, 80]], float)), [[20, 80]])


def test_remap_classes_drops_and_renumbers() -> None:
    d = sv.Detections(xyxy=np.zeros((3, 4)), confidence=np.ones(3), class_id=np.array([0, 7, 2]))
    out = remap_classes(d, {0: 0, 7: 1})  # COCO person->person, truck(7)->forklift
    assert out.class_id.tolist() == [0, 1]


def test_visualizations_render(tmp_path: Path) -> None:
    _, records, dets = _run(45)
    frame = _frame(44)
    last_records = [r for r in records if r.frame == 44]
    annotated = FrameAnnotator(CLASSES)(frame.image, dets[-1], last_records)
    assert annotated.shape == frame.image.shape and annotated.any()

    import cv2

    map_png = tmp_path / "map.png"
    cv2.imwrite(str(map_png), np.full((300, 400, 3), 80, np.uint8))
    fm = FloorMap(map_png, scale_px_per_m=30.0, offset_m=(0.0, 0.0))
    inset = MiniMap(fm, height_px=150, crop_bounds_m=(0, 10, 0, 6)).render(last_records)
    assert inset.shape[0] == 150
    assert overlay(annotated, inset).shape == annotated.shape

    n = plot_trajectories(records, tmp_path / "traj.png", floor_map=fm, camera_xy=(1.0, 1.0))
    assert n == 2 and (tmp_path / "traj.png").stat().st_size > 10_000


class _EdgeDetector(ScriptedDetector):
    """Adds a box cut off by the bottom image edge (y2 = 360) and one far outside the floor."""

    def __call__(self, image: np.ndarray) -> sv.Detections:
        d = super().__call__(image)
        extra = np.array([[300, 300, 330, 360], [600, 20, 620, 40]], dtype=float)
        return sv.Detections(
            xyxy=np.vstack([d.xyxy, extra]),
            confidence=np.array([0.9, 0.85, 0.9, 0.9]),
            class_id=np.array([0, 1, 0, 0]),
        )


def test_truncated_and_out_of_bounds_boxes_are_dropped() -> None:
    plane = GroundPlane(np.diag([PX_PER_M, PX_PER_M, 1.0]))
    tracker = ByteTrackTracker(frame_rate=FPS, minimum_consecutive_frames=2)
    pipe = TrackingPipeline(
        _EdgeDetector(),
        tracker,
        plane,
        KinematicsEstimator(),
        CLASSES,
        floor_bounds_m=(0.0, 11.0, 2.0, 7.0),  # excludes the box at y = 0.8 m
    )
    records = [r for i in range(10) for r in pipe.process(_frame(i))[1]]
    assert {r.cls for r in records} == {"person", "forklift"}
    assert len({r.track_id for r in records}) == 2  # only the two valid objects
    assert pipe.dropped["truncated"] > 0 and pipe.dropped["out_of_bounds"] > 0
