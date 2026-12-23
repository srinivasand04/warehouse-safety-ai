"""Frame -> detections -> tracks -> floor positions -> kinematics.

The pipeline only depends on the `Detector` protocol, so tests can inject a fake
detector and the real system can swap YOLO / RF-DETR / ONNX without changes here.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Protocol

import numpy as np
import supervision as sv

from vision.geometry.homography import GroundPlane
from vision.io.video import Frame
from vision.track.detector import Detector
from vision.track.kinematics import KinematicsEstimator
from vision.track.occlusion import OcclusionGuard


class Tracker(Protocol):
    def update(self, detections: sv.Detections) -> sv.Detections: ...


@dataclass(frozen=True, slots=True)
class TrackRecord:
    """One tracked object in one frame. This is the contract consumed by Step 3 (risk)."""

    frame: int
    t: float
    track_id: int
    cls: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    u: float  # floor-contact pixel (bottom-centre of the box)
    v: float
    x_m: float  # smoothed floor position, meters
    y_m: float
    vx: float  # m/s
    vy: float
    speed: float  # m/s
    heading_deg: float  # nan when stationary

    @classmethod
    def field_names(cls) -> list[str]:
        return [f.name for f in fields(cls)]

    def to_row(self) -> dict[str, Any]:
        d = asdict(self)
        return {
            k: (round(v, 4) if isinstance(v, float) and not math.isnan(v) else v)
            for k, v in d.items()
        }


def foot_points(xyxy: np.ndarray) -> np.ndarray:
    """Bottom-centre of each box: where the object touches the floor."""
    return np.column_stack([(xyxy[:, 0] + xyxy[:, 2]) / 2.0, xyxy[:, 3]])


class TrackingPipeline:
    def __init__(
        self,
        detector: Detector,
        tracker: Tracker,
        plane: GroundPlane,
        kinematics: KinematicsEstimator,
        class_names: list[str],
        forget_after_s: float = 2.0,
        floor_bounds_m: tuple[float, float, float, float] | None = None,
        edge_margin_px: int = 3,
        pixel_std: tuple[float, float] = (5.0, 10.0),
        occlusion: OcclusionGuard | None = None,
    ) -> None:
        """
        floor_bounds_m: (x_min, x_max, y_min, y_max) of the walkable floor; points outside
            are impossible (behind a wall) and are dropped.
        edge_margin_px: boxes whose bottom touches the image's bottom edge are cut off,
            so their 'feet' are not the real floor contact; they are not mapped.
        pixel_std: (horizontal, vertical) jitter of the foot point in pixels. Turned into a
            per-detection floor covariance via the homography Jacobian.
        occlusion: rebuilds the foot point of objects whose base is hidden (None = off).
        """
        self.detector = detector
        self.tracker = tracker
        self.plane = plane
        self.kin = kinematics
        self.class_names = class_names
        self.forget_after_s = forget_after_s
        self.floor_bounds_m = floor_bounds_m
        self.edge_margin_px = edge_margin_px
        self._pix_cov = np.diag(np.square(np.asarray(pixel_std, dtype=float)))
        self.occlusion = occlusion
        self._last_seen: dict[int, float] = {}
        self.dropped = {"truncated": 0, "out_of_bounds": 0, "not_floor": 0}

    def process(self, frame: Frame) -> tuple[sv.Detections, list[TrackRecord]]:
        dets = self.detector(frame.image)
        tracked = self.tracker.update(dets)
        if len(tracked) and tracked.tracker_id is not None:
            tracked = tracked[tracked.tracker_id >= 0]  # -1 = not yet confirmed
        records: list[TrackRecord] = []
        if len(tracked) == 0:
            self._forget(frame.timestamp_s)
            return tracked, records

        feet = foot_points(tracked.xyxy)
        if self.occlusion is not None:
            for i in range(len(tracked)):
                feet[i, 1] = self.occlusion.bottom_edge(
                    int(tracked.tracker_id[i]),
                    self.class_names[int(tracked.class_id[i])],
                    frame.timestamp_s,
                    tracked.xyxy[i],
                )
        on_floor = self.plane.is_on_floor_side(feet)
        world = self.plane.image_to_world(feet)
        jac = self.plane.jacobian_image_to_world(feet)
        conf = tracked.confidence if tracked.confidence is not None else np.ones(len(tracked))

        img_h = frame.image.shape[0]
        for i in range(len(tracked)):
            if not on_floor[i] or not np.all(np.isfinite(world[i])):
                self.dropped["not_floor"] += 1
                continue
            if tracked.xyxy[i, 3] >= img_h - self.edge_margin_px:
                self.dropped["truncated"] += 1
                continue
            if self.floor_bounds_m is not None and not self._in_bounds(world[i]):
                self.dropped["out_of_bounds"] += 1
                continue
            tid = int(tracked.tracker_id[i])
            self._last_seen[tid] = frame.timestamp_s
            cls = self.class_names[int(tracked.class_id[i])]
            meas_cov = jac[i] @ self._pix_cov @ jac[i].T
            k = self.kin.update(
                tid, frame.timestamp_s, float(world[i, 0]), float(world[i, 1]), meas_cov, cls
            )
            x1, y1, x2, y2 = (float(c) for c in tracked.xyxy[i])
            records.append(
                TrackRecord(
                    frame=frame.index,
                    t=frame.timestamp_s,
                    track_id=tid,
                    cls=cls,
                    conf=float(conf[i]),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    u=float(feet[i, 0]),
                    v=float(feet[i, 1]),
                    x_m=k.x,
                    y_m=k.y,
                    vx=k.vx,
                    vy=k.vy,
                    speed=k.speed,
                    heading_deg=k.heading_deg,
                )
            )
        self._forget(frame.timestamp_s)
        return tracked, records

    def _in_bounds(self, xy: np.ndarray) -> bool:
        x0, x1, y0, y1 = self.floor_bounds_m  # type: ignore[misc]
        return bool(x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1)

    def _forget(self, now: float) -> None:
        stale = {tid for tid, t in self._last_seen.items() if now - t > self.forget_after_s}
        if stale:
            for tid in stale:
                del self._last_seen[tid]
            self.kin.forget(set(self._last_seen))
            if self.occlusion is not None:
                self.occlusion.forget(self._last_seen)
