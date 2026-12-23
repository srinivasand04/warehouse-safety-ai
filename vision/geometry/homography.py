"""Ground-plane homography: map image pixels to floor coordinates in meters.

A homography H is a 3x3 matrix relating two planes. For a fixed camera, the warehouse
floor is a plane, so for any point ON THE FLOOR:

    [u, v, 1]^T  ~  H @ [x, y, 1]^T        (pixel <- world meters, up to scale)

Only floor-contact points are valid (e.g. the bottom-centre of a person's box, their
feet). A point in mid-air, like a head, would be projected to the wrong place.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _apply(h: FloatArray, pts: ArrayLike) -> FloatArray:
    """Apply a 3x3 homography to an (N, 2) array of points."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    homog = np.hstack([p, np.ones((len(p), 1))]) @ h.T
    w = homog[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = homog[:, :2] / w
    out[np.abs(w[:, 0]) < 1e-12] = np.nan
    return out


@dataclass(frozen=True)
class GroundPlane:
    """Bidirectional mapping between image pixels and floor meters for one camera."""

    world_to_image_h: FloatArray

    def __post_init__(self) -> None:
        h = np.asarray(self.world_to_image_h, dtype=np.float64)
        if h.shape != (3, 3):
            raise ValueError(f"Homography must be 3x3, got {h.shape}")
        if abs(np.linalg.det(h)) < 1e-12:
            raise ValueError("Homography is singular (points may be collinear)")
        object.__setattr__(self, "world_to_image_h", h / h[2, 2])
        object.__setattr__(self, "_image_to_world_h", np.linalg.inv(h))

    # ---------------------------------------------------------------- builders

    @classmethod
    def from_correspondences(cls, image_pts: ArrayLike, world_pts: ArrayLike) -> GroundPlane:
        """Fit H from >= 4 floor points whose pixel AND real-world positions you know.

        Typical sources: corners of floor tiles, lane markings, rack feet measured with a tape.
        With > 4 points, RANSAC rejects badly clicked outliers.
        """
        img = np.asarray(image_pts, dtype=np.float64).reshape(-1, 2)
        wld = np.asarray(world_pts, dtype=np.float64).reshape(-1, 2)
        if len(img) != len(wld) or len(img) < 4:
            raise ValueError("Need >= 4 matching image/world points")
        method = cv2.RANSAC if len(img) > 4 else 0
        h, _ = cv2.findHomography(wld, img, method, ransacReprojThreshold=3.0)
        if h is None:
            raise ValueError("cv2.findHomography failed: check points are not collinear")
        return cls(h)

    @classmethod
    def from_nvidia_calibration(cls, path: str | Path, camera_id: str) -> GroundPlane:
        """Load the `homography` field of an NVIDIA PhysicalAI-SmartSpaces calibration.json."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for sensor in data["sensors"]:
            if sensor["id"] == camera_id:
                return cls(np.array(sensor["homography"], dtype=np.float64))
        raise KeyError(f"{camera_id} not found in {path}")

    # ---------------------------------------------------------------- transforms

    def image_to_world(self, pts: ArrayLike) -> FloatArray:
        """(N, 2) pixels -> (N, 2) meters on the floor."""
        return _apply(self._image_to_world_h, pts)  # type: ignore[attr-defined]

    def world_to_image(self, pts: ArrayLike) -> FloatArray:
        """(N, 2) meters on the floor -> (N, 2) pixels."""
        return _apply(self.world_to_image_h, pts)

    def jacobian_image_to_world(self, pts: ArrayLike, eps: float = 0.5) -> FloatArray:
        """(N, 2, 2) local d(world)/d(pixel): how many meters one pixel is worth at each point.

        Far from the camera one pixel spans much more floor than up close, so this is used to
        turn a pixel-level measurement noise into a meter-level one (perspective-aware).
        """
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        du = (self.image_to_world(p + [eps, 0]) - self.image_to_world(p - [eps, 0])) / (2 * eps)
        dv = (self.image_to_world(p + [0, eps]) - self.image_to_world(p - [0, eps])) / (2 * eps)
        return np.stack([du, dv], axis=2)

    def is_on_floor_side(self, pts: ArrayLike) -> NDArray[np.bool_]:
        """False for pixels above the horizon, which have no valid floor position."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        w = np.hstack([p, np.ones((len(p), 1))]) @ self._image_to_world_h[2]  # type: ignore[attr-defined]
        # The sign of w at the image bottom-centre is the 'floor' sign for this camera.
        ref = np.array([0.0, 1e6, 1.0]) @ self._image_to_world_h[2]  # type: ignore[attr-defined]
        return np.sign(w) == np.sign(ref)

    def reprojection_error_m(self, image_pts: ArrayLike, world_pts: ArrayLike) -> float:
        """Mean distance (meters) between known world points and their mapped pixels."""
        est = self.image_to_world(image_pts)
        return float(np.nanmean(np.linalg.norm(est - np.asarray(world_pts, float), axis=1)))


@dataclass(frozen=True)
class FloorMap:
    """Top-down floor-plan image.

    map x = (world x + offset x) * scale;  map y = image height - (world y + offset y) * scale,
    because world y points up in the plan and pixel rows count down.
    """

    image_path: Path
    scale_px_per_m: float
    offset_m: tuple[float, float]

    @classmethod
    def from_nvidia_calibration(
        cls, calib_path: str | Path, camera_id: str, map_path: str | Path
    ) -> FloorMap:
        data = json.loads(Path(calib_path).read_text(encoding="utf-8"))
        s = next(x for x in data["sensors"] if x["id"] == camera_id)
        t = s["translationToGlobalCoordinates"]
        return cls(Path(map_path), float(s["scaleFactor"]), (float(t["x"]), float(t["y"])))

    def world_to_map(self, pts: ArrayLike, height_px: int) -> FloatArray:
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        px = (p + np.array(self.offset_m)) * self.scale_px_per_m
        px[:, 1] = height_px - px[:, 1]
        return px

    def extent_m(self, width_px: int, height_px: int) -> tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max) of the map image in world meters, for imshow."""
        ox, oy = self.offset_m
        s = self.scale_px_per_m
        return (-ox, width_px / s - ox, -oy, height_px / s - oy)


def camera_floor_position(extrinsic: ArrayLike) -> FloatArray:
    """Camera centre in world coords: C = -R^T t (useful to sanity-check a calibration)."""
    e = np.asarray(extrinsic, dtype=np.float64)
    return -e[:, :3].T @ e[:, 3]
