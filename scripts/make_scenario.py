"""SIMULATED test scenarios: made-up movements with a known right answer.

    python scripts/make_scenario.py                    # near_miss -> outputs/track/Sim_NearMiss/
    python scripts/make_scenario.py --scenario all     # write every scenario
    python scripts/make_scenario.py --check            # run them all, print PASS / FAIL
    python scripts/make_scenario.py --record           # for the dashboard's Play button
    python -m api.replay --tracks outputs/track/Sim_NearMiss/tracks.csv --forecast

Why they exist: every forklift in the NVIDIA clips is parked, so the real video can never show a
collision alert. A good alarm must also stay silent when nothing is wrong, so some scenarios pass
only if there is NO alert. The data is labelled "Sim_" everywhere.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.config import PROJECT_ROOT, get_settings, load_yaml

logger = logging.getLogger("make_scenario")

FPS = 15.0
NOISE_M = 0.02
FIELDS = [
    *("frame", "t", "track_id", "cls", "conf", "x1", "y1", "x2", "y2", "u", "v"),
    *("x_m", "y_m", "vx", "vy", "speed", "heading_deg"),
]
Positions = dict[int, tuple[str, float, float]]  # {track id: (class, x, y)} in floor meters
Alert = tuple[str, str, tuple[int, ...]]  # (kind, severity, track ids)


@dataclass(frozen=True)
class Scenario:
    camera_id: str
    positions: Callable[[float], Positions]
    duration_s: float
    rule_alerts: frozenset[Alert]  # exactly these, no more and no fewer
    forecast_pairs: frozenset[tuple[int, int]] = frozenset()  # (forklift, person)
    in_forklift_box: frozenset[int] = frozenset()  # people seen inside forklift #1's image box


def _drive_and_brake(t: float, x0: float, v: float, a: float, t_brake: float) -> float:
    if t <= t_brake:
        return x0 + v * t
    d = min(t - t_brake, v / a)
    return x0 + v * t_brake + v * d - a * d * d / 2


def near_miss(t: float) -> Positions:
    """Forklift at 2.2 m/s brakes hard for a worker who steps out in front of it."""
    x = _drive_and_brake(t, -8.0, 2.2, 4.0, 5.0) + max(0.0, t - 9.0)
    return {
        1: ("forklift", x, -5.0),
        2: ("person", 5.2, min(-11.0 + 1.15 * t, 4.0)),  # crosses the lane at t = 5.2 s
        3: ("person", -3.0 + 0.9 * t, 2.0),  # walks parallel, far away: must stay silent
        4: ("person", 6.5, 6.0),  # stands still
        5: ("person", 2.0 + 2.0 * math.cos(0.5 * t), 6.0 + 2.0 * math.sin(0.5 * t)),
    }


def two_people(t: float) -> Positions:
    """Forklift passes 1.5 m beside two standing workers."""
    return {
        1: ("forklift", -5.0 + 1.8 * t, -5.0),
        2: ("person", -0.5, -3.5),
        3: ("person", 4.0, -6.5),
    }


def close_call(t: float) -> Positions:
    """Forklift heads for a worker but slows down in time and stops 3.7 m away."""
    return {
        1: ("forklift", _drive_and_brake(t, -6.0, 2.2, 1.5, 3.0), -5.0),
        2: ("person", 5.9, -5.0),
        3: ("person", 0.0, 4.0),
    }


def dock_lane(t: float) -> Positions:
    """A worker walks into the forbidden dock lane, waits, and leaves. The forklift is parked."""
    x = max(-7.2, -3.0 - t) if t < 7 else min(-3.0, -7.2 + (t - 7))
    return {1: ("forklift", 2.0, -7.0), 2: ("person", x, 0.0)}


def dock_lane_forklift(t: float) -> Positions:
    """The same, while a forklift is driving in the lane (away from the worker)."""
    x = max(-7.2, -4.0 - t) if t < 6 else min(-4.0, -7.2 + (t - 6))
    return {1: ("forklift", -7.3, 4.0 + 0.8 * t), 2: ("person", x, 1.0)}


def safe_pass(t: float) -> Positions:
    """A forklift drives by; everybody keeps at least 6 m away."""
    return {
        1: ("forklift", -5.0 + 1.5 * t, -7.0),
        2: ("person", 4.0 - 0.9 * t, 0.0),
        3: ("person", 5.0, 3.0),
    }


def parked_forklift(t: float) -> Positions:
    """A worker walks 1.2 m past a parked forklift."""
    return {1: ("forklift", 0.0, -3.0), 2: ("person", -5.0 + 1.2 * t, -4.2)}


def driver(t: float) -> Positions:
    """The driver sits on the forklift: 0 m apart, but not in danger."""
    x = -4.0 + 1.5 * max(0.0, t - 2.0)
    return {
        1: ("forklift", x, -5.0),
        2: ("person", x + 0.1, -5.0),
        3: ("person", 0.0, 4.0),
    }


def driver_moving(t: float) -> Positions:
    """As `driver`, but the forklift is already moving when the camera first sees it."""
    x = -5.0 + 1.5 * t
    return {
        1: ("forklift", x, -5.0),
        2: ("person", x + 0.1, -5.0),
        3: ("person", 0.0, 4.0),
    }


def worker_in_path(t: float) -> Positions:
    """A worker stands in the forklift's path. The camera sees them in front of the forklift, so
    their box lies inside the forklift's box, like a driver's. They are not the driver."""
    x = _drive_and_brake(t, -5.0, 1.5, 3.0, 4.5)
    return {
        1: ("forklift", x, -5.0),
        2: ("person", 4.0, -5.0),
        3: ("person", 0.0, 4.0),
    }


def _hit(severity: str, *people: int) -> frozenset[Alert]:
    return frozenset(("collision", severity, (1, p)) for p in people)


SCENARIOS: dict[str, Scenario] = {
    "near_miss": Scenario(
        "Sim_NearMiss", near_miss, 16.0, _hit("CRITICAL", 2), frozenset({(1, 2)})
    ),
    "two_people": Scenario(
        "Sim_TwoPeople", two_people, 8.0, _hit("CRITICAL", 2, 3), frozenset({(1, 2), (1, 3)})
    ),
    "close_call": Scenario(
        "Sim_CloseCall", close_call, 9.0, _hit("WARNING", 2), frozenset({(1, 2)})
    ),
    "dock_lane": Scenario("Sim_DockLane", dock_lane, 12.0, frozenset({("zone", "WARNING", (2,))})),
    "dock_lane_forklift": Scenario(
        "Sim_DockLaneForklift", dock_lane_forklift, 10.0, frozenset({("zone", "CRITICAL", (2,))})
    ),
    "safe_pass": Scenario("Sim_SafePass", safe_pass, 9.0, frozenset()),
    "parked_forklift": Scenario("Sim_ParkedForklift", parked_forklift, 8.0, frozenset()),
    "driver": Scenario("Sim_Driver", driver, 9.0, frozenset(), in_forklift_box=frozenset({2})),
    "driver_moving": Scenario(
        "Sim_DriverMoving", driver_moving, 8.0, frozenset(), in_forklift_box=frozenset({2})
    ),
    "worker_in_path": Scenario(
        "Sim_WorkerInPath",
        worker_in_path,
        8.0,
        _hit("CRITICAL", 2),
        frozenset({(1, 2)}),
        in_forklift_box=frozenset({2}),
    ),
}


def scenario_rows(name: str = "near_miss", seed: int = 0) -> list[dict[str, object]]:
    sc = SCENARIOS[name]
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    h = 1 / FPS
    for frame in range(int(sc.duration_s * FPS)):
        t = frame * h
        t0 = max(0.0, t - h)
        now, before, nxt = sc.positions(t), sc.positions(t0), sc.positions(t + h)
        for tid, (cls, x, y) in now.items():
            dt = (t + h) - t0
            vx, vy = (nxt[tid][1] - before[tid][1]) / dt, (nxt[tid][2] - before[tid][2]) / dt
            speed = math.hypot(vx, vy)
            # Fake image boxes: apart from each other, except people inside the forklift's box.
            x1 = 100.0 + 250.0 * tid
            box = (x1, 200.0, x1 + (200 if cls == "forklift" else 60), 400.0)
            if tid in sc.in_forklift_box:
                box = (420.0, 220.0, 480.0, 360.0)
            nx, ny = rng.normal(0, NOISE_M, 2)
            heading = round(math.degrees(math.atan2(vy, vx)), 2) if speed > 0.15 else "nan"
            values = [
                frame, round(t, 4), tid, cls, 0.9, *box, (box[0] + box[2]) / 2, box[3],
                round(x + nx, 4), round(y + ny, 4), round(vx, 4), round(vy, 4), round(speed, 4),
                heading,
            ]  # fmt: skip
            rows.append(dict(zip(FIELDS, values, strict=True)))
    return rows


def write_scenario(name: str, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(scenario_rows(name))
    return out


def run_scenario(name: str, tracks: Path, monitor: object | None = None) -> tuple[set, set]:
    """(rule alerts, forecast pairs) that the real engine raises on a written scenario."""
    from api.events import AlertMessage
    from api.replay import build_engine, iter_run, load_tracks

    engine, manager = build_engine(load_yaml("configs/risk.yaml"))
    latest: dict[str, AlertMessage] = {}
    camera = SCENARIOS[name].camera_id
    for _, events in iter_run(load_tracks(tracks), engine, manager, camera, "check", monitor):
        latest |= {e.alert_id: e for e in events if isinstance(e, AlertMessage)}
    rule = {(a.kind, a.severity, tuple(a.track_ids)) for a in latest.values() if a.source == "rule"}
    return rule, {tuple(a.track_ids) for a in latest.values() if a.source == "forecast"}


def check_all() -> int:
    from forecast.predictor import build_monitor

    failed = 0
    for name, sc in SCENARIOS.items():
        path = write_scenario(name, _default_path(name))
        monitor = build_monitor(load_yaml("configs/forecast.yaml"), PROJECT_ROOT)
        rule, early = run_scenario(name, path, monitor)
        ok = rule == sc.rule_alerts and early == sc.forecast_pairs
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:<19} rules {len(rule)}  forecast {len(early)}")
        if not ok:
            print(
                f"      expected {set(sc.rule_alerts) or '{}'} / {set(sc.forecast_pairs) or '{}'}"
            )
            print(f"      got      {rule or '{}'} / {early or '{}'}")
    print(f"{len(SCENARIOS) - failed} of {len(SCENARIOS)} scenarios passed")
    return 1 if failed else 0


def _record(camera: str, tracks: Path, folder: Path) -> None:
    from api.demo import save_recording
    from api.replay import build_engine, iter_run, load_tracks
    from core.power import use_full_speed
    from forecast.predictor import build_monitor

    use_full_speed()
    engine, manager = build_engine(load_yaml("configs/risk.yaml"))
    try:
        monitor = build_monitor(load_yaml("configs/forecast.yaml"), PROJECT_ROOT)
    except FileNotFoundError as exc:
        logger.warning("%s recorded without forecasts: %s", camera, exc)
        monitor = None
    run = iter_run(load_tracks(tracks), engine, manager, camera, "recording", monitor)
    save_recording(run, folder / f"{camera}.jsonl")


def record_all(folder: Path) -> int:
    """Save every scenario, and the real clip if it was tracked, for the Play button."""
    tracks = {sc.camera_id: write_scenario(n, _default_path(n)) for n, sc in SCENARIOS.items()}
    cfg = load_yaml("configs/stream.yaml")
    staged = [c["tracks_csv"] for c in cfg["cameras"].values() if c.get("tracks_csv")]
    for real in (PROJECT_ROOT / p for p in [*staged, cfg["replay"]["tracks_csv"]]):
        if real.exists():
            tracks = {real.parent.name: real} | tracks  # the longest first
        else:
            logger.warning("%s not found, so that video cannot be played", real)
    with ProcessPoolExecutor(max_workers=3) as pool:  # 3: leaves room for the Docker build
        for job in [pool.submit(_record, cam, path, folder) for cam, path in tracks.items()]:
            job.result()
    print(f"{len(tracks)} recordings written to {folder}")
    return 0


def _default_path(name: str) -> Path:
    return PROJECT_ROOT / "outputs" / "track" / SCENARIOS[name].camera_id / "tracks.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write or check simulated test scenarios")
    parser.add_argument("--scenario", default="near_miss", choices=[*SCENARIOS, "all"])
    parser.add_argument("--out", help="output file (default: outputs/track/<camera>/tracks.csv)")
    parser.add_argument("--check", action="store_true", help="run all and print PASS / FAIL")
    parser.add_argument("--record", action="store_true", help="save all for the Play button")
    args = parser.parse_args(argv)
    if args.record:
        demo_dir = load_yaml("configs/stream.yaml")["api"]["demo_dir"]
        return record_all(get_settings().data_path / demo_dir)
    if args.check:
        return check_all()
    if args.out and args.scenario == "all":
        parser.error("--out needs a single --scenario")
    for name in SCENARIOS if args.scenario == "all" else [args.scenario]:
        out = Path(args.out) if args.out else _default_path(name)
        print(f"Simulated scenario written to {write_scenario(name, out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
