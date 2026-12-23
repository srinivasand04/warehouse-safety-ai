"""Floor-plan metadata per camera, for the dashboard map.

world meters -> map pixels = (world + offset_m) * scale_px_per_m   (NVIDIA SmartSpaces convention,
same as vision.geometry.homography.FloorMap; re-implemented here so the API needs no OpenCV).
The dashboard places the image in meter coordinates and draws objects directly at (x_m, y_m).
"""

from __future__ import annotations

import json
import logging
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from core.config import load_yaml

logger = logging.getLogger(__name__)


class ZoneOut(BaseModel):
    name: str
    polygon_m: list[tuple[float, float]]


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


def png_size(path: Path) -> tuple[int, int]:
    """(width, height) from the PNG header, without an imaging library."""
    with path.open("rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"{path} is not a PNG")
    w, h = struct.unpack(">II", head[16:24])
    return int(w), int(h)


def _resolve(p: str, root: Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else root / q


def load_camera_maps(
    cameras: Mapping[str, Mapping[str, Any]], data_root: Path
) -> tuple[dict[str, CameraMap], dict[str, Path]]:
    """Config `cameras:` -> (metadata per camera, image path per camera that has one)."""
    maps: dict[str, CameraMap] = {}
    images: dict[str, Path] = {}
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
                    )
                )
                images[cam_id] = img
        else:
            logger.warning("Floor map for %s not found (%s / %s); grid only", cam_id, img, cal)
        maps[cam_id] = info
    return maps, images
