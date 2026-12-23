"""Drawing: annotated camera frames, live mini-map, and the final top-down trajectory plot."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from vision.geometry.homography import FloorMap
from vision.track.pipeline import TrackRecord

# BGR colours per class (OpenCV) and hex for matplotlib.
CLASS_BGR = {"person": (235, 140, 30), "forklift": (0, 165, 255)}
CLASS_HEX = {"person": "#1e8ceb", "forklift": "#ffa500"}
DEFAULT_BGR = (200, 200, 200)


class FrameAnnotator:
    """Boxes + '#id class speed' labels on the camera image (trails live on the mini-map)."""

    def __init__(self, class_names: list[str]) -> None:
        palette = sv.ColorPalette(
            [
                sv.Color(r=c[2], g=c[1], b=c[0])
                for c in (CLASS_BGR.get(n, DEFAULT_BGR) for n in class_names)
            ]
        )
        self.box = sv.BoxAnnotator(color=palette, color_lookup=sv.ColorLookup.CLASS, thickness=2)
        self.label = sv.LabelAnnotator(
            color=palette, color_lookup=sv.ColorLookup.CLASS, text_scale=0.5, text_padding=4
        )

    def __call__(
        self, image: np.ndarray, dets: sv.Detections, records: list[TrackRecord]
    ) -> np.ndarray:
        out = image.copy()
        if len(dets) == 0:
            return out
        by_id = {r.track_id: r for r in records}
        labels = []
        for tid in dets.tracker_id:
            r = by_id.get(int(tid))
            labels.append(f"#{tid} {r.cls} {r.speed:.1f}m/s" if r else f"#{tid}")
        out = self.box.annotate(out, dets)
        return self.label.annotate(out, dets, labels=labels)


class MiniMap:
    """Top-down floor plan with live positions, heading arrows and short trails."""

    def __init__(
        self,
        floor_map: FloorMap,
        height_px: int = 400,
        trail: int = 60,
        crop_bounds_m: tuple[float, float, float, float] | None = None,
        margin_m: float = 1.0,
    ) -> None:
        """crop_bounds_m: (x_min, x_max, y_min, y_max) to show; default = the whole map image."""
        img = cv2.imread(str(floor_map.image_path))
        if img is None:
            raise FileNotFoundError(floor_map.image_path)
        self.base = img
        self.fm = floor_map
        h, w = img.shape[:2]
        if crop_bounds_m is not None:
            x0, x1, y0, y1 = crop_bounds_m
            (u0, v0), (u1, v1) = floor_map.world_to_map(
                [[x0 - margin_m, y0 - margin_m], [x1 + margin_m, y1 + margin_m]], h
            ).astype(int)
            self.crop = (
                max(0, min(u0, u1)),
                max(0, min(v0, v1)),
                min(w, max(u0, u1)),
                min(h, max(v0, v1)),
            )
        else:
            self.crop = (0, 0, w, h)
        self.scale = height_px / (self.crop[3] - self.crop[1])
        self.trails: dict[int, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=trail)
        )

    def render(
        self,
        records: list[TrackRecord],
        *,
        zones: list[tuple[np.ndarray, tuple[int, int, int]]] | None = None,
        links: list[tuple[tuple[float, float], tuple[float, float], tuple[int, int, int]]]
        | None = None,
    ) -> np.ndarray:
        """zones: (polygon in meters, BGR) drawn translucent; links: (xy_a, xy_b, BGR) lines."""
        canvas = self.base.copy()
        map_h = canvas.shape[0]
        if zones:
            layer = canvas.copy()
            for poly, color in zones:
                pts = self.fm.world_to_map(poly, map_h).astype(np.int32)
                cv2.fillPoly(layer, [pts], color)
                cv2.polylines(canvas, [pts], True, color, 3, cv2.LINE_AA)
            canvas = cv2.addWeighted(layer, 0.3, canvas, 0.7, 0)
        for r in records:
            self.trails[r.track_id].append((r.x_m, r.y_m))
        live = {r.track_id for r in records}
        for tid in list(self.trails):
            if tid not in live:
                del self.trails[tid]
        for r in records:
            color = CLASS_BGR.get(r.cls, DEFAULT_BGR)
            pts = self.fm.world_to_map(np.array(self.trails[r.track_id]), map_h).astype(np.int32)
            if len(pts) > 1:
                cv2.polylines(canvas, [pts], False, color, 3, cv2.LINE_AA)
            p = tuple(int(v) for v in pts[-1])
            cv2.circle(canvas, p, 9 if r.cls == "forklift" else 6, color, -1, cv2.LINE_AA)
            if not math.isnan(r.heading_deg):
                tip = self.fm.world_to_map([[r.x_m + r.vx, r.y_m + r.vy]], map_h).astype(int)[0]
                cv2.arrowedLine(canvas, p, tuple(int(v) for v in tip), color, 2, tipLength=0.3)
        for a, b, color in links or []:
            pa, pb = self.fm.world_to_map([a, b], map_h).astype(int)
            cv2.line(canvas, tuple(int(v) for v in pa), tuple(int(v) for v in pb), color, 5)
        u0, v0, u1, v1 = self.crop
        canvas = canvas[v0:v1, u0:u1]
        h, w = canvas.shape[:2]
        return cv2.resize(
            canvas, (int(w * self.scale), int(h * self.scale)), interpolation=cv2.INTER_AREA
        )


def overlay(frame: np.ndarray, inset: np.ndarray, margin: int = 12) -> np.ndarray:
    """Paste `inset` into the top-right corner of `frame` with a border."""
    out = frame.copy()
    h, w = inset.shape[:2]
    y0, x0 = margin, out.shape[1] - w - margin
    out[y0 : y0 + h, x0 : x0 + w] = inset
    cv2.rectangle(out, (x0 - 1, y0 - 1), (x0 + w, y0 + h), (255, 255, 255), 2)
    return out


def plot_trajectories(
    records: list[TrackRecord],
    out_path: Path,
    *,
    floor_map: FloorMap | None = None,
    camera_xy: tuple[float, float] | None = None,
    min_duration_s: float = 1.0,
    title: str = "Top-down trajectories",
) -> int:
    """Save a matplotlib top-down plot. Returns the number of tracks drawn."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tracks: dict[int, list[TrackRecord]] = defaultdict(list)
    for r in records:
        tracks[r.track_id].append(r)
    tracks = {k: v for k, v in tracks.items() if v[-1].t - v[0].t >= min_duration_s}

    fig, ax = plt.subplots(figsize=(10, 8), dpi=120)
    if floor_map is not None:
        img = plt.imread(str(floor_map.image_path))
        h, w = img.shape[:2]
        ax.imshow(img, extent=floor_map.extent_m(w, h), alpha=0.85)
    drawn: set[str] = set()
    for tid, rs in tracks.items():
        xs = [r.x_m for r in rs]
        ys = [r.y_m for r in rs]
        cls = rs[0].cls
        color = CLASS_HEX.get(cls, "#aaaaaa")
        ax.plot(
            xs,
            ys,
            "-",
            color=color,
            lw=1.6 if cls == "person" else 3,
            alpha=0.9,
            label=cls if cls not in drawn else None,
        )
        ax.plot(xs[0], ys[0], "o", color=color, ms=4)
        ax.plot(xs[-1], ys[-1], ">", color=color, ms=6)
        ax.annotate(str(tid), (xs[-1], ys[-1]), fontsize=7, color="white")
        drawn.add(cls)
    if camera_xy is not None:
        ax.plot(*camera_xy, "s", color="red", ms=9, label="camera")

    all_x = [r.x_m for rs in tracks.values() for r in rs]
    all_y = [r.y_m for rs in tracks.values() for r in rs]
    if all_x:
        pad = 3.0
        ax.set_xlim(
            min(all_x + ([camera_xy[0]] if camera_xy else [])) - pad,
            max(all_x + ([camera_xy[0]] if camera_xy else [])) + pad,
        )
        ax.set_ylim(
            min(all_y + ([camera_xy[1]] if camera_xy else [])) - pad,
            max(all_y + ([camera_xy[1]] if camera_xy else [])) + pad,
        )
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"{title} ({len(tracks)} tracks >= {min_duration_s:.0f} s)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return len(tracks)
