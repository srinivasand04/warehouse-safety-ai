"""A small floor map for the phone: who is where at the moment of the alert.

Drawn from positions, so no picture of a worker leaves the building.
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from api.events import TrackFrame
from api.maps import CameraMap

WIDTH_PX = 900
BACKGROUND, GRID = (24, 31, 40), (45, 55, 68)
PERSON, FORKLIFT, DRIVER = (46, 204, 113), (255, 176, 32), (154, 163, 173)
DANGER = (224, 32, 27)


Bounds = tuple[float, float, float, float]  # x_min, x_max, y_min, y_max in meters


def _bounds(cam: CameraMap | None, frame: TrackFrame) -> Bounds:
    if cam and cam.view_bounds_m:
        return cam.view_bounds_m
    xs, ys = [o.x_m for o in frame.objects] or [0.0], [o.y_m for o in frame.objects] or [0.0]
    return min(xs) - 3, max(xs) + 3, min(ys) - 3, max(ys) + 3


def _size(b: Bounds) -> tuple[int, int]:
    return WIDTH_PX, max(1, round((b[3] - b[2]) * WIDTH_PX / (b[1] - b[0])))


def load_floor(cam: CameraMap, plan: Path) -> Image.Image | None:
    """The visible part of the floor plan. Takes seconds for a big plan, so it is done once, at
    the start; an alert must not wait for it."""
    s, off, h = cam.scale_px_per_m, cam.offset_m, cam.image_height_px
    if not (s and off and h and cam.view_bounds_m):
        return None
    x0, x1, y0, y1 = cam.view_bounds_m
    left, right = (x0 + off[0]) * s, (x1 + off[0]) * s
    top, bottom = h - (y1 + off[1]) * s, h - (y0 + off[1]) * s
    size = _size(cam.view_bounds_m)
    with Image.open(plan) as src:
        area = src.crop((round(left), round(top), round(right), round(bottom)))
        area = area.convert("RGB").resize(size)
    return Image.blend(area, Image.new("RGB", size, BACKGROUND), 0.45)


def draw_floor(
    frame: TrackFrame,
    danger_ids: list[int],
    cam: CameraMap | None = None,
    floor: Image.Image | None = None,
) -> bytes:
    """JPEG with danger zones, everybody's position, and the people of the alert circled in red."""
    x0, x1, y0, y1 = bounds = _bounds(cam, frame)
    k = WIDTH_PX / (x1 - x0)

    def px(x: float, y: float) -> tuple[float, float]:
        return (x - x0) * k, (y1 - y) * k  # world y points up, picture rows go down

    img = floor.copy() if floor else Image.new("RGB", _size(bounds), BACKGROUND)
    draw = ImageDraw.Draw(img, "RGBA")
    if not floor:
        for m in range(int(x0), int(x1) + 1):
            draw.line([px(m, y0), px(m, y1)], fill=GRID)
        for m in range(int(y0), int(y1) + 1):
            draw.line([px(x0, m), px(x1, m)], fill=GRID)
    font = ImageFont.load_default(26)
    for z in cam.zones if cam else []:
        corners = [px(*p) for p in z.polygon_m]
        draw.polygon(corners, fill=(*DANGER, 60), outline=(*DANGER, 255))

    at = {o.track_id: px(o.x_m, o.y_m) for o in frame.objects}
    pair = [at[i] for i in danger_ids if i in at]
    if len(pair) > 1:
        draw.line(pair, fill=DANGER, width=5)
    for o in frame.objects:
        x, y = at[o.track_id]
        truck = o.cls == "forklift"
        r = (0.6 if truck else 0.3) * k
        color = DRIVER if o.operator else FORKLIFT if truck else PERSON
        if o.track_id in danger_ids:
            draw.ellipse([x - r - 14, y - r - 14, x + r + 14, y + r + 14], outline=DANGER, width=6)
        shape = draw.rectangle if truck else draw.ellipse
        shape([x - r, y - r, x + r, y + r], fill=color)
        draw.text(
            (x + r + 16, y - r - 16), f"#{o.track_id}", font=font, fill="white",
            stroke_width=2, stroke_fill="black",
        )  # fmt: skip
    out = io.BytesIO()
    img.save(out, "JPEG", quality=85)
    return out.getvalue()
