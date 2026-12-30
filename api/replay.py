"""Replay a saved run to Kafka at real-time speed, as if the cameras were live.

    python -m api.replay                         # configs/stream.yaml, real time
    python -m api.replay --speed 4 --loop        # 4x, forever (a new run_id each pass)
    python -m api.replay --forecast              # + Step 4 paths and early warnings
    python -m api.replay --dry-run --speed 0     # no Kafka: log events, check vs alerts.json

The Step 3 risk engine is re-run frame by frame on tracks.csv, so the stream carries the real
alert lifecycle (opened -> escalated -> closed) at the moment it happened, interleaved with
the positions. alerts.json only has each alert's final state, so it is used as a check:
the replayed alerts must match it.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import math
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from api.bus import AnyEvent, EventBus, InMemoryBus, KafkaBus
from api.events import AlertMessage, AlertSource, TrackFrame, TrackPoint
from core.config import PROJECT_ROOT, get_settings, load_yaml
from core.logging import setup_logging
from core.power import use_full_speed
from risk.engine import AlertEvent, AlertManager, ObjectState, RiskConfig, RiskEngine
from risk.zones import load_zones

if TYPE_CHECKING:
    from forecast.predictor import ForecastMonitor  # needs torch: only loaded with --forecast

logger = logging.getLogger("api.replay")

_REQUIRED = ("frame", "t", "track_id", "cls", "x1", "y1", "x2", "y2", "x_m", "y_m")


@dataclass(frozen=True, slots=True)
class TrackRow:
    """One tracks.csv row; satisfies risk.engine.ObjectState without importing the vision stack."""

    frame: int
    t: float
    track_id: int
    cls: str
    x1: float
    y1: float
    x2: float
    y2: float
    x_m: float
    y_m: float
    vx: float
    vy: float
    speed: float
    heading_deg: float


def _f(row: Mapping[str, str], key: str) -> float:
    v = row.get(key, "")
    return float(v) if v not in ("", None) else math.nan


def load_tracks(path: Path) -> dict[int, list[TrackRow]]:
    """tracks.csv (Step 2) -> {frame: [TrackRow]}, frames sorted."""
    by_frame: dict[int, list[TrackRow]] = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in _REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        for row in reader:
            rec = TrackRow(
                frame=int(row["frame"]),
                t=float(row["t"]),
                track_id=int(row["track_id"]),
                cls=row["cls"],
                **{k: _f(row, k) for k in ("x1", "y1", "x2", "y2", "x_m", "y_m")},
                vx=_f(row, "vx"),
                vy=_f(row, "vy"),
                speed=_f(row, "speed"),
                heading_deg=_f(row, "heading_deg"),
            )
            by_frame[rec.frame].append(rec)
    return dict(sorted(by_frame.items()))


def _r(v: float | None, nd: int = 3) -> float | None:
    return None if v is None or not math.isfinite(v) else round(v, nd)


def to_track_frame(
    records: Sequence[ObjectState],
    operators: set[int],
    camera_id: str,
    run_id: str,
    futures: Mapping[int, np.ndarray] | None = None,
) -> TrackFrame:
    r0 = records[0]
    futures = futures or {}
    return TrackFrame(
        camera_id=camera_id,
        run_id=run_id,
        t=round(r0.t, 3),
        frame=r0.frame,
        objects=[
            TrackPoint(
                track_id=r.track_id,
                cls=r.cls,
                x_m=round(r.x_m, 3),
                y_m=round(r.y_m, 3),
                vx=_r(r.vx),
                vy=_r(r.vy),
                speed=_r(r.speed),
                heading_deg=_r(r.heading_deg, 1),
                operator=r.track_id in operators,
                future=[(round(float(x), 2), round(float(y), 2)) for x, y in futures[r.track_id]]
                if r.track_id in futures
                else None,
                box=(round(r.x1), round(r.y1), round(r.x2), round(r.y2)),
            )
            for r in records
            if math.isfinite(r.x_m) and math.isfinite(r.y_m)
        ],
    )


def to_alert_message(
    e: AlertEvent,
    frame: int,
    camera_id: str,
    run_id: str,
    positions: Mapping[int, tuple[float, float]],
    horizon_s: float | None = None,
) -> AlertMessage:
    """Snapshot an engine AlertEvent (its Alert is mutable) into an immutable message.

    horizon_s: set for forecast alerts (how far ahead the model looks), None for rule alerts.
    """
    a = e.alert
    source: AlertSource = "rule" if horizon_s is None else "forecast"
    person = a.track_ids[-1]  # collision: (forklift, person); zone: (person,)
    loc = positions.get(person)
    return AlertMessage(
        camera_id=camera_id,
        run_id=run_id,
        t=round(e.t, 3),
        frame=frame,
        event=e.type,  # type: ignore[arg-type]  # "opened" | "escalated" | "closed"
        alert_id=AlertMessage.make_id(camera_id, run_id, a.id, source),
        seq=a.id,
        source=source,
        horizon_s=horizon_s,
        kind=a.kind,  # type: ignore[arg-type]
        severity=a.severity.name,  # type: ignore[arg-type]
        track_ids=list(a.track_ids),
        zone=a.zone,
        start_t=round(a.start_t, 3),
        end_t=round(max(a.last_t, a.start_t), 3),
        min_ttc_s=_r(a.min_ttc_s),
        min_distance_m=_r(a.min_distance_m),
        reasons=list(a.reasons),
        location_m=(round(loc[0], 3), round(loc[1], 3)) if loc else None,
    )


class EventBuilder:
    """Rules + forecast for one run: the objects of a frame in, events out.

    With a `monitor`, positions also carry the 3 s forecast and forecast alerts are added.
    """

    def __init__(
        self,
        engine: RiskEngine,
        manager: AlertManager,
        camera_id: str,
        run_id: str,
        monitor: ForecastMonitor | None = None,
    ) -> None:
        self.engine, self.manager, self.monitor = engine, manager, monitor
        self.camera_id, self.run_id = camera_id, run_id

    def step(
        self, t: float, idx: int, records: Sequence[ObjectState], always: bool = False
    ) -> list[AnyEvent]:
        """always: also send a frame without objects (live: the floor is empty now)."""
        engine, cam, run = self.engine, self.camera_id, self.run_id
        hazards = engine.evaluate(records)
        events: list[AnyEvent] = []
        futures, early = {}, []
        if self.monitor is not None:
            futures, early = self.monitor.step(
                t, idx, records, engine.last_active, engine.last_operators
            )
        if records:
            events.append(to_track_frame(records, engine.last_operators, cam, run, futures))
        elif always:
            events.append(
                TrackFrame(camera_id=cam, run_id=run, t=round(t, 3), frame=idx, objects=[])
            )
        positions = {r.track_id: (r.x_m, r.y_m) for r in records}
        for e in early:
            horizon = self.monitor.horizon_s if self.monitor else None
            events.append(to_alert_message(e, idx, cam, run, positions, horizon))
        for e in self.manager.update(t, idx, hazards):
            events.append(to_alert_message(e, idx, cam, run, positions))
        return events

    def close(self, t: float, idx: int) -> list[AnyEvent]:
        """End of the run: closes every open alert."""
        cam, run = self.camera_id, self.run_id
        out: list[AnyEvent] = [
            to_alert_message(e, idx, cam, run, {}) for e in self.manager.flush(t)
        ]
        if self.monitor is not None:
            horizon = self.monitor.horizon_s
            out += [to_alert_message(e, idx, cam, run, {}, horizon) for e in self.monitor.flush(t)]
        return out


def iter_run(
    by_frame: dict[int, list[TrackRow]],
    engine: RiskEngine,
    manager: AlertManager,
    camera_id: str,
    run_id: str,
    monitor: ForecastMonitor | None = None,
) -> Iterator[tuple[float, list[AnyEvent]]]:
    """Yield (video time, events at that time) frame by frame, like `python -m risk.run`."""
    if not by_frame:
        return
    builder = EventBuilder(engine, manager, camera_id, run_id, monitor)
    frames = list(by_frame)
    stride = int(np.median(np.diff(frames))) if len(frames) > 1 else 1
    last_t = by_frame[frames[0]][0].t
    for idx in range(frames[0], frames[-1] + 1, stride):
        records = by_frame.get(idx, [])
        last_t = records[0].t if records else last_t
        yield last_t, builder.step(last_t, idx, records)
    if closing := builder.close(last_t, frames[-1]):
        yield last_t, closing


@dataclass
class ReplayStats:
    frames: int = 0
    track_frames: int = 0
    alert_events: Counter[str] = field(default_factory=Counter)
    alerts: dict[str, AlertMessage] = field(default_factory=dict)  # alert_id -> latest message

    def add(self, ev: AnyEvent) -> None:
        if isinstance(ev, TrackFrame):
            self.track_frames += 1
        else:
            self.alert_events[ev.event] += 1
            self.alerts[ev.alert_id] = ev


async def replay(
    batches: Iterable[tuple[float, list[AnyEvent]]],
    bus: EventBus,
    topics: Mapping[str, str],
    speed: float = 1.0,
    publish_tracks: bool = True,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> ReplayStats:
    """Publish each batch when its video time comes up (speed <= 0: no waiting)."""
    stats = ReplayStats()
    t0: float | None = None
    wall0 = 0.0
    for t, events in batches:
        stats.frames += 1
        if speed > 0:
            if t0 is None:
                t0, wall0 = t, clock()
            delay = wall0 + (t - t0) / speed - clock()
            if delay > 0:
                await sleep(delay)
        now = datetime.now(UTC)
        for ev in events:
            if isinstance(ev, TrackFrame) and not publish_tracks:
                continue
            ev = ev.model_copy(update={"emitted_at": now})  # stamp at send time, not build time
            topic = topics["tracks"] if isinstance(ev, TrackFrame) else topics["alerts"]
            await bus.publish(topic, ev)
            stats.add(ev)
            if isinstance(ev, AlertMessage):
                logger.info(
                    "t=%5.1fs %-9s %-8s %s %s %s",
                    ev.t,
                    ev.event,
                    ev.severity,
                    ev.alert_id,
                    ev.kind,
                    "; ".join(ev.reasons),
                )
    return stats


def compare_with_saved(
    alerts: Mapping[str, AlertMessage], saved: list[dict[str, Any]]
) -> list[str]:
    """Differences between the replayed alerts and a saved alerts.json (empty = match)."""
    diffs: list[str] = []
    by_seq = {m.seq: m for m in alerts.values() if m.source == "rule"}
    if len(by_seq) != len(saved):
        diffs.append(f"alert count: replay {len(by_seq)} vs saved {len(saved)}")
    for s in saved:
        m = by_seq.get(int(s["id"]))
        if m is None:
            diffs.append(f"alert #{s['id']} missing from replay")
            continue
        for key, mine in (
            ("kind", m.kind),
            ("severity", m.severity),
            ("track_ids", m.track_ids),
            ("zone", m.zone),
        ):
            if s.get(key) != mine:
                diffs.append(f"alert #{s['id']} {key}: replay {mine!r} vs saved {s.get(key)!r}")
    return diffs


def _project_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def build_engine(risk_cfg: Mapping[str, Any]) -> tuple[RiskEngine, AlertManager]:
    zones = load_zones(risk_cfg.get("zones"))
    engine = RiskEngine(RiskConfig.from_dict(risk_cfg.get("engine")), zones)
    return engine, AlertManager(**risk_cfg.get("alerts", {}))


def _monitor(rcfg: Mapping[str, Any]) -> ForecastMonitor:
    from forecast.predictor import build_monitor

    return build_monitor(
        load_yaml(rcfg.get("forecast_config", "configs/forecast.yaml")), PROJECT_ROOT
    )


async def _run(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    rcfg = cfg.get("replay", {})
    topics = cfg["kafka"]["topics"]
    tracks_path = _project_path(args.tracks or rcfg["tracks_csv"])
    if not tracks_path.exists():
        logger.error("tracks.csv not found: %s (run python -m vision.track.run first)", tracks_path)
        return 1
    camera_id = args.camera or tracks_path.parent.name
    by_frame = load_tracks(tracks_path)
    if not by_frame:
        logger.error("No tracks in %s", tracks_path)
        return 1
    risk_cfg = load_yaml(rcfg.get("risk_config", "configs/risk.yaml"))
    speed = rcfg.get("speed", 1.0) if args.speed is None else args.speed
    publish_tracks = rcfg.get("publish_tracks", True) and not args.no_tracks

    if args.dry_run:
        bus: EventBus = InMemoryBus()
    else:
        kcfg = cfg["kafka"]
        bus = KafkaBus(
            get_settings().kafka_bootstrap_servers,
            kcfg["client_id"],
            topics=topics.values(),
            partitions=kcfg.get("partitions", 3),
        )
    await bus.start()
    try:
        n_pass = 0
        while True:
            n_pass += 1
            run_id = args.run_id or f"replay-{datetime.now(UTC):%Y%m%dT%H%M%S}"
            if args.loop and args.run_id:
                run_id = f"{args.run_id}-{n_pass}"
            logger.info(
                "Replaying %s (%d frames) as camera=%s run=%s speed=%s -> %s",
                tracks_path,
                len(by_frame),
                camera_id,
                run_id,
                speed,
                "in-memory (dry run)" if args.dry_run else ", ".join(topics.values()),
            )
            engine, manager = build_engine(risk_cfg)
            monitor = _monitor(rcfg) if args.forecast else None
            batches = iter_run(by_frame, engine, manager, camera_id, run_id, monitor)
            stats = await replay(batches, bus, topics, speed, publish_tracks)
            logger.info(
                "Done: %d frames, %d track frames, %d alerts, events %s",
                stats.frames,
                stats.track_frames,
                len(stats.alerts),
                dict(stats.alert_events),
            )
            saved_path = _project_path(rcfg.get("saved_alerts_dir", "outputs/risk"))
            saved_path = saved_path / camera_id / "alerts.json"
            if saved_path.exists():
                diffs = compare_with_saved(
                    stats.alerts, json.loads(saved_path.read_text(encoding="utf-8"))
                )
                if diffs:
                    logger.warning("Replay differs from %s:\n  %s", saved_path, "\n  ".join(diffs))
                else:
                    logger.info("Replay matches %s", saved_path)
            if not args.loop:
                return 0
    finally:
        await bus.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay tracks + alerts to Kafka in real time")
    parser.add_argument("--config", default="configs/stream.yaml")
    parser.add_argument("--tracks", help="tracks.csv (default: replay.tracks_csv in the config)")
    parser.add_argument("--camera", help="camera_id (default: the tracks.csv folder name)")
    parser.add_argument("--run-id", help="run_id (default: replay-<UTC timestamp>)")
    parser.add_argument("--speed", type=float, help="1 = real time, 0 = no waiting")
    parser.add_argument("--loop", action="store_true", help="repeat forever")
    parser.add_argument("--no-tracks", action="store_true", help="publish alerts only")
    parser.add_argument("--forecast", action="store_true", help="add 3 s forecasts (needs torch)")
    parser.add_argument("--dry-run", action="store_true", help="no Kafka; log events only")
    args = parser.parse_args(argv)

    setup_logging(get_settings().log_level)
    use_full_speed()
    cfg = load_yaml(args.config)
    try:
        return asyncio.run(_run(args, cfg))
    except KeyboardInterrupt:
        logger.info("Stopped")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
