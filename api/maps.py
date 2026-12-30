"""Floor-plan metadata per camera, for the dashboard map.

map px x = (world x + offset x) * scale;  map px y = height - (world y + offset y) * scale
World y points up in the plan image, pixel rows go down. (Checked by projecting the plan into the
camera picture: the forklifts painted on it land on the real ones only this way round.)
The dashboard places the image in meter coordinates and draws objects directly at (x_m, y_m).
"""

from __future__ import annotations

import json
import logging
import math
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from core.config import load_yaml

logger = logging.getLogger(__name__)


class ZoneOut(BaseModel):
    name: str
    polygon_m: list[tuple[float, float]]


class CameraPose(BaseModel):
    """Where the camera hangs and what it sees, for the 3D view."""

    position_m: tuple[float, float, float]  # x, y, height
    forward: tuple[float, float, float]  # unit viewing direction, z up
    vertical_fov_deg: float
    frame_width_px: int
    frame_height_px: int


class ExpectedAlert(BaseModel):
    """One alert that a recording must raise, for the dashboard's "Check the app" page."""

    source: Literal["rule", "forecast"]
    kind: Literal["collision", "zone"]
    severity: Literal["WARNING", "CRITICAL"] | None = None  # None = either one is fine
    track_ids: list[int]


class CameraMap(BaseModel):
    camera_id: str
    has_image: bool
    image_width_px: int | None = None
    image_height_px: int | None = None
    scale_px_per_m: float | None = None
    offset_m: tuple[float, float] | None = None
    view_bounds_m: tuple[float, float, float, float] | None = None  # x_min, x_max, y_min, y_max
    zones: list[ZoneOut] = []
    expected: str | None = None  # test scenarios: what the viewer should see
    expected_alerts: list[ExpectedAlert] | None = None  # exactly these; None = not checked
    pose: CameraPose | None = None
    live: bool = False  # a camera: pictures come from vision.live
    has_video: bool = False  # GET /cameras/{id}/video
    can_play: bool = False  # POST /cameras/{id}/play


def png_size(path: Path) -> tuple[int, int]:
    """(width, height) from the PNG header, without an imaging library."""
    with path.open("rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"{path} is not a PNG")
    w, h = struct.unpack(">II", head[16:24])
    return int(w), int(h)


def camera_pose(sensor: Mapping[str, Any]) -> CameraPose | None:
    """Pose from an NVIDIA calibration entry; None if it has no matrices."""
    e, k = sensor.get("extrinsicMatrix"), sensor.get("intrinsicMatrix")
    if not e or not k:
        return None
    size = {a["name"]: a["value"] for a in sensor.get("attributes", [])}
    width, height = int(size.get("frameWidth", 1920)), int(size.get("frameHeight", 1080))
    # x_cam = R x + t, so the centre is -R^T t and the viewing direction is R's third row.
    x, y, z = (-sum(e[r][c] * e[r][3] for r in range(3)) for c in range(3))
    return CameraPose(
        position_m=(x, y, z),
        forward=(e[2][0], e[2][1], e[2][2]),
        vertical_fov_deg=math.degrees(2 * math.atan(height / 2 / k[1][1])),
        frame_width_px=width,
        frame_height_px=height,
    )


def _resolve(p: str, root: Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else root / q


def load_camera_maps(
    cameras: Mapping[str, Mapping[str, Any]], data_root: Path
) -> tuple[dict[str, CameraMap], dict[str, Path], dict[str, Path]]:
    """Config `cameras:` -> (metadata per camera, floor-plan paths, video paths)."""
    maps: dict[str, CameraMap] = {}
    images: dict[str, Path] = {}
    videos: dict[str, Path] = {}
    for cam_id, c in cameras.items():
        zones: list[ZoneOut] = []
        if c.get("risk_config"):
            for z in load_yaml(c["risk_config"]).get("zones") or []:
                zones.append(ZoneOut(name=z["name"], polygon_m=[tuple(p) for p in z["polygon"]]))
        bounds = c.get("view_bounds_m")
        info = CameraMap(
            camera_id=cam_id,
            has_image=False,
            view_bounds_m=tuple(bounds) if bounds else None,
            zones=zones,
            expected=c.get("expected"),
            expected_alerts=c.get("expected_alerts"),
            live=bool(c.get("live")),
        )
        img = _resolve(c["floor_map"], data_root) if c.get("floor_map") else None
        cal = _resolve(c["calibration"], data_root) if c.get("calibration") else None
        if img and cal and img.exists() and cal.exists():
            data = json.loads(cal.read_text(encoding="utf-8"))
            sensor_id = c.get("sensor_id", cam_id)
            s = next((x for x in data.get("sensors", []) if x.get("id") == sensor_id), None)
            if s is None:
                logger.warning("Camera %s not in %s; map without image", sensor_id, cal)
            else:
                t = s["translationToGlobalCoordinates"]
                w, h = png_size(img)
                info = info.model_copy(
                    update=dict(
                        has_image=True,
                        image_width_px=w,
                        image_height_px=h,
                        scale_px_per_m=float(s["scaleFactor"]),
                        offset_m=(float(t["x"]), float(t["y"])),
                        pose=camera_pose(s),
                    )
                )
                images[cam_id] = img
        else:
            logger.warning("Floor map for %s not found (%s / %s); grid only", cam_id, img, cal)
        video = _resolve(c["video"], data_root) if c.get("video") else None
        if video and video.exists():
            info = info.model_copy(update={"has_video": True})
            videos[cam_id] = video
        maps[cam_id] = info
    return maps, images, videos
