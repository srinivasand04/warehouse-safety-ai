"""CLI: tracks.csv (Step 2) -> hazards + debounced alerts + demo video + timeline.

    python -m risk.run                      # uses configs/risk.yaml
    python -m risk.run --tracks path/to/tracks.csv --no-video

Outputs in outputs/risk/<video stem>/:
    alerts.json    one entry per alert (start/end, severity, min TTC, reasons)
    hazards.csv    every per-frame hazard (before debouncing)
    demo.mp4       source video with boxes, alert links, banner and mini-map with zones
    timeline.png   alert Gantt chart
    summary.json   counts and settings
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.config import PROJECT_ROOT, get_settings, load_yaml
from core.logging import setup_logging
from core.power import use_full_speed
from risk.engine import Alert, AlertEvent, AlertManager, Hazard, RiskConfig, RiskEngine, Severity
from risk.zones import Zone, load_zones
from vision.geometry.homography import FloorMap
from vision.io.video import VideoReader
from vision.track.pipeline import TrackRecord
from vision.track.visualize import CLASS_BGR, DEFAULT_BGR, MiniMap, overlay

logger = logging.getLogger("risk")

SEVERITY_BGR = {Severity.WARNING: (0, 190, 255), Severity.CRITICAL: (0, 0, 255)}
SEVERITY_HEX = {Severity.WARNING: "#ffbe00", Severity.CRITICAL: "#e0201b"}
ZONE_BGR = (60, 60, 220)
OPERATOR_BGR = (160, 160, 160)


def load_tracks(path: Path) -> dict[int, list[TrackRecord]]:
    """tracks.csv -> {frame: [TrackRecord]} (frames with no objects are absent)."""
    ints = {"frame", "track_id"}
    by_frame: dict[int, list[TrackRecord]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            kw: dict[str, Any] = {}
            for k, v in row.items():
                if k == "cls":
                    kw[k] = v
                elif k in ints:
                    kw[k] = int(v)
                else:
                    kw[k] = float(v) if v not in ("", "nan") else math.nan
            rec = TrackRecord(**kw)
            by_frame[rec.frame].append(rec)
    return dict(sorted(by_frame.items()))


def _project_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _data_path(p: str, data_root: Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else data_root / q


def _event_text(e: AlertEvent) -> str:
    a = e.alert
    who = (
        f"forklift #{a.track_ids[0]} <-> person #{a.track_ids[1]}"
        if a.kind == "collision"
        else f"person #{a.track_ids[0]} in {a.zone}"
    )
    nums = []
    if a.min_ttc_s is not None:
        nums.append(f"min TTC {a.min_ttc_s:.1f}s")
    if a.min_distance_m is not None:
        nums.append(f"min dist {a.min_distance_m:.1f}m")
    extra = f" ({', '.join(nums)})" if nums else ""
    return f"alert #{a.id} {e.type} {a.severity.name} {who}: {'; '.join(a.reasons)}{extra}"


class DemoRenderer:
    def __init__(self, minimap: MiniMap | None, zones: list[Zone]) -> None:
        self.minimap = minimap
        self.zones = zones

    def __call__(
        self,
        image: np.ndarray,
        records: list[TrackRecord],
        hazards: list[Hazard],
        active: list[Alert],
        operators: set[int],
        t: float,
    ) -> np.ndarray:
        out = image.copy()
        by_id = {r.track_id: r for r in records}
        alert_sev: dict[int, Severity] = {}
        for a in active:
            for tid in a.track_ids:
                alert_sev[tid] = max(alert_sev.get(tid, a.severity), a.severity)

        for r in records:
            if r.track_id in operators:
                color, thick, label = OPERATOR_BGR, 1, f"#{r.track_id} operator"
            elif r.track_id in alert_sev:
                color, thick = SEVERITY_BGR[alert_sev[r.track_id]], 4
                label = f"#{r.track_id} {r.cls} {r.speed:.1f}m/s"
            else:
                color, thick = CLASS_BGR.get(r.cls, DEFAULT_BGR), 2
                label = f"#{r.track_id} {r.cls} {r.speed:.1f}m/s"
            p1, p2 = (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2))
            cv2.rectangle(out, p1, p2, color, thick)
            _label(out, label, (p1[0], p1[1] - 4), color)

        hz_by_key = {h.key: h for h in hazards}
        links = []
        for a in active:
            if a.kind != "collision" or not all(t_ in by_id for t_ in a.track_ids):
                continue
            ra, rb = by_id[a.track_ids[0]], by_id[a.track_ids[1]]
            color = SEVERITY_BGR[a.severity]
            pa, pb = (int(ra.u), int(ra.v)), (int(rb.u), int(rb.v))
            cv2.line(out, pa, pb, color, 4, cv2.LINE_AA)
            h = hz_by_key.get(a.key)
            if h is not None:
                has_ttc = h.ttc_s is not None and h.ttc_s > 0  # 0 = already within contact radius
                txt = f"TTC {h.ttc_s:.1f}s" if has_ttc else f"{h.distance_m:.1f}m"
                mid = ((pa[0] + pb[0]) // 2, (pa[1] + pb[1]) // 2)
                _label(out, txt, mid, color, scale=0.8)
            links.append(((ra.x_m, ra.y_m), (rb.x_m, rb.y_m), color))

        self._banner(out, active, t)
        if self.minimap is not None:
            zones = [(z.polygon_m, ZONE_BGR) for z in self.zones]
            inset = self.minimap.render(records, zones=zones, links=links)
            out = overlay(out, inset)
        return out

    @staticmethod
    def _banner(img: np.ndarray, active: list[Alert], t: float) -> None:
        lines = sorted(active, key=lambda a: (-a.severity, a.id))[:4]
        y = 40
        status = "ALL CLEAR" if not lines else f"{len(active)} ACTIVE ALERT(S)"
        color = (40, 160, 40) if not lines else SEVERITY_BGR[lines[0].severity]
        _label(img, f"t={t:5.1f}s  {status}", (16, y), color, scale=0.9)
        for a in lines:
            y += 36
            who = (
                f"forklift #{a.track_ids[0]} - person #{a.track_ids[1]}"
                if a.kind == "collision"
                else f"person #{a.track_ids[0]} in {a.zone}"
            )
            _label(img, f"{a.severity.name}: {who}", (16, y), SEVERITY_BGR[a.severity], 0.75)


def _label(
    img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], scale=0.55
) -> None:
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = max(0, org[0]), max(h + base, org[1])
    cv2.rectangle(img, (x, y - h - base), (x + w + 6, y + base // 2), color, -1)
    txt = (0, 0, 0) if sum(color) > 400 else (255, 255, 255)
    cv2.putText(img, text, (x + 3, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, txt, 2, cv2.LINE_AA)


def plot_timeline(alerts: list[Alert], t0: float, t1: float, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(alerts, key=lambda a: (a.start_t, a.id))
    fig, ax = plt.subplots(figsize=(10, max(2.0, 0.35 * len(rows) + 1.2)))
    for i, a in enumerate(rows):
        ax.barh(i, max(a.duration_s, 0.1), left=a.start_t, color=SEVERITY_HEX[a.severity])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(
        [
            f"#{a.id} fk{a.track_ids[0]}-p{a.track_ids[1]}"
            if a.kind == "collision"
            else f"#{a.id} p{a.track_ids[0]} {a.zone}"
            for a in rows
        ],
        fontsize=8,
    )
    ax.invert_yaxis()
    ax.set_xlim(t0, t1)
    ax.set_xlabel("time (s)")
    ax.set_title(f"Alerts ({len(rows)}): orange = WARNING, red = CRITICAL")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collision-risk alerts from tracks.csv")
    parser.add_argument("--config", default="configs/risk.yaml")
    parser.add_argument("--tracks", help="Override tracks.csv path")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level)
    use_full_speed()
    cfg = load_yaml(args.config)
    tcfg = load_yaml(cfg["track_config"])
    data_root = settings.data_path
    source = _data_path(tcfg["source"], data_root)
    stem = source.stem

    tracks_path = _project_path(
        args.tracks or cfg.get("tracks_csv") or Path(tcfg["output"]["dir"]) / stem / "tracks.csv"
    )
    if not tracks_path.exists():
        logger.error("tracks.csv not found: %s (run python -m vision.track.run first)", tracks_path)
        return 1
    by_frame = load_tracks(tracks_path)
    if not by_frame:
        logger.error("No tracks in %s", tracks_path)
        return 1
    frames = list(by_frame)
    stride = int(np.median(np.diff(frames))) if len(frames) > 1 else 1
    first, last = frames[0], frames[-1]
    logger.info("Loaded %d frames from %s (stride %d)", len(frames), tracks_path, stride)

    zones = load_zones(cfg.get("zones"))
    engine = RiskEngine(RiskConfig.from_dict(cfg.get("engine")), zones)
    manager = AlertManager(**cfg.get("alerts", {}))

    out_dir = _project_path(cfg["output"]["dir"]) / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    make_video = cfg["output"].get("video", True) and not args.no_video

    writer = renderer = reader = None
    if make_video:
        cal = tcfg["calibration"]
        minimap = None
        if cal.get("type") == "nvidia" and cal.get("floor_map"):
            fm = FloorMap.from_nvidia_calibration(
                _data_path(cal["file"], data_root),
                cal["camera_id"],
                _data_path(cal["floor_map"], data_root),
            )
            bounds = cal.get("floor_bounds_m")
            minimap = MiniMap(fm, crop_bounds_m=tuple(bounds) if bounds else None)
        renderer = DemoRenderer(minimap, zones)
        reader = VideoReader(source)
        reader.open()

    hazard_rows: list[dict[str, Any]] = []
    operators_seen: set[int] = set()
    started = time.perf_counter()
    try:
        if reader is not None:
            n = (last - first) // stride + 1
            frame_iter = (
                (f.index, f.timestamp_s, f.image)
                for f in reader.frames(stride=stride, start=first, max_frames=n)
            )
        else:
            frame_iter = (
                (i, by_frame[i][0].t if i in by_frame else math.nan, None)
                for i in range(first, last + 1, stride)
            )
        last_t = 0.0
        for idx, t, image in frame_iter:
            records = by_frame.get(idx, [])
            if math.isnan(t):
                t = last_t
            last_t = t
            hazards = engine.evaluate(records)
            operators = engine.last_operators
            operators_seen |= operators
            for h in hazards:
                hazard_rows.append(
                    {
                        "frame": idx,
                        "t": round(t, 4),
                        "kind": h.kind,
                        "severity": h.severity.name,
                        "track_ids": " ".join(map(str, h.track_ids)),
                        "distance_m": None if h.distance_m is None else round(h.distance_m, 3),
                        "ttc_s": None if h.ttc_s is None else round(h.ttc_s, 3),
                        "zone": h.zone,
                        "reasons": "; ".join(h.reasons),
                    }
                )
            for e in manager.update(t, idx, hazards):
                logger.info("t=%.1fs %s", t, _event_text(e))
            if image is not None and renderer is not None:
                frame_out = renderer(image, records, hazards, manager.active, operators, t)
                if writer is None:
                    h_, w_ = frame_out.shape[:2]
                    writer = cv2.VideoWriter(
                        str(out_dir / "demo.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        reader.info.fps / stride,
                        (w_, h_),
                    )
                writer.write(frame_out)
        for e in manager.flush(last_t):
            logger.debug("%s", _event_text(e))
    finally:
        if writer is not None:
            writer.release()
        if reader is not None:
            reader.close()
    elapsed = time.perf_counter() - started

    alerts = manager.alerts
    (out_dir / "alerts.json").write_text(
        json.dumps([a.to_dict() for a in alerts], indent=2), encoding="utf-8"
    )
    fields = [
        "frame",
        "t",
        "kind",
        "severity",
        "track_ids",
        "distance_m",
        "ttc_s",
        "zone",
        "reasons",
    ]
    with (out_dir / "hazards.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(hazard_rows)
    t0 = by_frame[first][0].t
    t1 = by_frame[last][0].t
    plot_timeline(alerts, t0, t1, out_dir / "timeline.png")

    def count(pred) -> int:
        return sum(1 for a in alerts if pred(a))

    summary = {
        "tracks_csv": str(tracks_path.relative_to(PROJECT_ROOT))
        if tracks_path.is_relative_to(PROJECT_ROOT)
        else str(tracks_path),
        "frames": (last - first) // stride + 1,
        "video_seconds": round(t1 - t0, 2),
        "processing_seconds": round(elapsed, 2),
        "hazard_frames": len({r["frame"] for r in hazard_rows}),
        "alerts": len(alerts),
        "alerts_by_severity": {s.name: count(lambda a, s=s: a.severity == s) for s in Severity},
        "alerts_by_kind": {k: count(lambda a, k=k: a.kind == k) for k in ("collision", "zone")},
        "operators_ignored": sorted(operators_seen),
        "min_ttc_s": min((a.min_ttc_s for a in alerts if a.min_ttc_s is not None), default=None),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Summary: %s", json.dumps(summary))
    logger.info("Outputs in %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
