"""Forecast on tracks.csv: early warnings, and how much earlier they come than the rules.

    python -m forecast.run                                             # Camera_0025
    python -m forecast.run --tracks outputs/track/Sim_NearMiss/tracks.csv

Outputs in outputs/forecast/<camera>/: alerts.json, summary.json, forecast.png
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from api.replay import build_engine, load_tracks
from core.config import PROJECT_ROOT, get_settings, load_yaml
from core.logging import setup_logging
from forecast.predictor import Futures, build_monitor
from risk.engine import Alert

logger = logging.getLogger("forecast.run")


def lead_times(forecast: list[Alert], rule: list[Alert]) -> dict[str, float]:
    """Seconds between the forecast alert and the rule alert for the same forklift-person pair."""
    first_rule: dict[tuple[int, ...], float] = {}
    for a in rule:
        if a.kind == "collision":
            first_rule.setdefault(a.track_ids, a.start_t)
    out: dict[str, float] = {}
    for a in forecast:
        if a.track_ids in first_rule and str(a.track_ids) not in out:
            out[str(a.track_ids)] = round(first_rule[a.track_ids] - a.start_t, 2)
    return out


def plot(by_frame: dict[int, list[Any]], shots: list[tuple[float, Futures]], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"person": "#1e88e5", "forklift": "#f59e0b"}
    paths: dict[int, tuple[str, list[tuple[float, float, float]]]] = {}
    for recs in by_frame.values():
        for r in recs:
            paths.setdefault(r.track_id, (r.cls, []))[1].append((r.t, r.x_m, r.y_m))
    fig, axes = plt.subplots(1, len(shots), figsize=(5 * len(shots), 6), squeeze=False)
    for ax, (t, futures) in zip(axes[0], shots, strict=True):
        for tid, fut in futures.items():
            cls, pts = paths[tid]
            p = np.array(pts)
            past = p[(p[:, 0] <= t) & (p[:, 0] >= t - 2)]
            real = p[(p[:, 0] >= t) & (p[:, 0] <= t + 3)]
            ax.plot(past[:, 1], past[:, 2], color=colors[cls], lw=2)
            ax.plot(real[:, 1], real[:, 2], color="#9e9e9e", lw=1)
            ax.plot(fut[:, 0], fut[:, 1], "--", color=colors[cls], lw=1.5)
            ax.plot(*past[-1, 1:], "o", color=colors[cls], ms=9 if cls == "forklift" else 5)
        ax.set(title=f"t = {t:.1f} s", xlabel="x (m)", ylabel="y (m)", aspect="equal")
        ax.invert_yaxis()
        ax.grid(alpha=0.3)
    fig.suptitle("solid = last 2 s, dashed = 3 s forecast, grey = what really happened")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Trajectory forecast -> early warnings")
    parser.add_argument("--config", default="configs/forecast.yaml")
    parser.add_argument("--risk-config", default="configs/risk.yaml")
    parser.add_argument("--tracks", default="outputs/track/Camera_0025/tracks.csv")
    args = parser.parse_args(argv)
    setup_logging(get_settings().log_level)
    cfg = load_yaml(args.config)
    tracks = Path(args.tracks)
    tracks = tracks if tracks.is_absolute() else PROJECT_ROOT / tracks
    try:
        by_frame = load_tracks(tracks)
        monitor = build_monitor(cfg, PROJECT_ROOT)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    engine, manager = build_engine(load_yaml(args.risk_config))

    frames = sorted(by_frame)
    marks = {frames[int(len(frames) * q)] for q in (0.3, 0.5, 0.7)}
    shots: list[tuple[float, Futures]] = []
    t, spent = 0.0, 0.0
    for frame in frames:
        recs = by_frame[frame]
        t = recs[0].t
        manager.update(t, frame, engine.evaluate(recs))
        t0 = time.perf_counter()
        futures, events = monitor.step(t, frame, recs, engine.last_active, engine.last_operators)
        spent += time.perf_counter() - t0
        for e in events:
            a = e.alert
            logger.info(
                "t=%5.1fs forecast #%d %-9s %-8s forklift #%d - person #%d: contact in %.1fs",
                t, a.id, e.type, a.severity.name, *a.track_ids, a.min_ttc_s or 0.0,
            )  # fmt: skip
        if frame in marks:
            shots.append((t, dict(futures)))
    manager.flush(t)
    monitor.flush(t)

    out_dir = PROJECT_ROOT / cfg["predict"]["output_dir"] / tracks.parent.name
    out_dir.mkdir(parents=True, exist_ok=True)
    alerts = monitor.manager.alerts
    summary = {
        "tracks_csv": str(tracks),
        "frames": len(frames),
        "ms_per_frame": round(1000 * spent / max(len(frames), 1), 2),
        "forecast_alerts": len(alerts),
        "rule_collision_alerts": sum(a.kind == "collision" for a in manager.alerts),
        "lead_time_s": lead_times(alerts, manager.alerts),
    }
    (out_dir / "alerts.json").write_text(
        json.dumps([a.to_dict() for a in alerts], indent=2), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(by_frame, shots, out_dir / "forecast.png")
    logger.info("Summary: %s", json.dumps(summary))
    logger.info("Outputs in %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
