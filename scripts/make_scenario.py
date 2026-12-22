"""Write a SIMULATED near-miss as tracks.csv, to test collision alerts end to end.

    python scripts/make_scenario.py          # -> outputs/track/Sim_NearMiss/tracks.csv
    python -m api.replay --tracks outputs/track/Sim_NearMiss/tracks.csv

Why it exists: every forklift in the NVIDIA clips is parked, so the real demo video can never
show a collision alert. Here a forklift drives down an aisle at 2.2 m/s and brakes hard for a
worker who steps out in front of it. The data is made up and labelled "Sim_" everywhere.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from core.config import PROJECT_ROOT

FPS = 15.0
DURATION_S = 16.0
NOISE_M = 0.02
FIELDS = [
    "frame",
    "t",
    "track_id",
    "cls",
    "conf",
    "x1",
    "y1",
    "x2",
    "y2",
    "u",
    "v",
    "x_m",
    "y_m",
    "vx",
    "vy",
    "speed",
    "heading_deg",
]


def forklift_x(t: float) -> float:
    """Drives +x at 2.2 m/s, brakes at 4 m/s^2 from t = 5 s, stands still, drives on at 9 s."""
    v, a, t_brake, x0 = 2.2, 4.0, 5.0, -8.0
    t_stop = v / a
    x_brake = x0 + v * t_brake
    if t <= t_brake:
        return x0 + v * t
    if t <= t_brake + t_stop:
        d = t - t_brake
        return x_brake + v * d - a * d * d / 2
    x_stop = x_brake + v * t_stop / 2
    return x_stop + max(0.0, t - 9.0) * 1.0


def positions(t: float) -> dict[int, tuple[str, float, float]]:
    """{track id: (class, x, y)} at time t. Forklift lane: y = -5."""
    crossing = -11.0 + 1.15 * t  # crosses the lane at t = 5.2 s, just in front of the forks
    return {
        1: ("forklift", forklift_x(t), -5.0),
        2: ("person", 5.2, min(crossing, 4.0)),
        3: ("person", -3.0 + 0.9 * t, 2.0),  # walks parallel, far away: must stay silent
        4: ("person", 6.5, 6.0),  # stands still
        5: ("person", 2.0 + 2.0 * math.cos(0.5 * t), 6.0 + 2.0 * math.sin(0.5 * t)),
    }


def scenario_rows(seed: int = 0) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    h = 1 / FPS
    for frame in range(int(DURATION_S * FPS)):
        t = frame * h
        now, before = positions(t), positions(max(0.0, t - h))
        nxt = positions(t + h)
        for tid, (cls, x, y) in now.items():
            dt = (t + h) - max(0.0, t - h)
            vx, vy = (nxt[tid][1] - before[tid][1]) / dt, (nxt[tid][2] - before[tid][2]) / dt
            speed = math.hypot(vx, vy)
            # Fake, non-overlapping image boxes: the replay needs them for the driver filter.
            x1 = 100.0 + 250.0 * tid
            box = (x1, 200.0, x1 + (200 if cls == "forklift" else 60), 400.0)
            nx, ny = rng.normal(0, NOISE_M, 2)
            heading = round(math.degrees(math.atan2(vy, vx)), 2) if speed > 0.15 else "nan"
            values = [
                frame, round(t, 4), tid, cls, 0.9, *box, (box[0] + box[2]) / 2, box[3],
                round(x + nx, 4), round(y + ny, 4), round(vx, 4), round(vy, 4), round(speed, 4),
                heading,
            ]  # fmt: skip
            rows.append(dict(zip(FIELDS, values, strict=True)))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a simulated near-miss tracks.csv")
    parser.add_argument("--out", default="outputs/track/Sim_NearMiss/tracks.csv")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out = out if out.is_absolute() else PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(scenario_rows())
    print(f"Simulated scenario written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
