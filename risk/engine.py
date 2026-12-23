"""Rule-based risk engine: per-frame hazards -> debounced alerts.

Per frame (RiskEngine.evaluate):
  1. drop forklift operators: a 'person' whose box stays inside a forklift box for most
     of its track and who moves with that forklift (a pedestrian passing behind it is inside
     only briefly; a worker standing in its path is inside but does not move with it)
  2. radius graph over floor positions -> candidate person-forklift pairs only
  3. for each pair with an *active* forklift (moving now, or within the last
     `vehicle_active_hold_s` - a forklift that just braked next to someone is a near-miss;
     walking up to a long-parked forklift is not): TTC + distance
  4. people inside zones they are forbidden from

Over time (AlertManager.update): a hazard must persist `open_after_s` before an alert
opens (kills one-frame flicker), and must be absent `close_after_s` before it closes
(hysteresis, so one missed detection does not end and re-open the same alert).
While pending, gaps up to `pending_gap_s` are tolerated (a person missed for 2 frames
must not reset the count).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Protocol

import numpy as np

from risk.graph import bipartite_edges, radius_graph
from risk.ttc import encounter
from risk.zones import Zone

MIN_SPEED_SAMPLES = 3  # a brand-new track needs a few samples before it can count as moving


class Severity(IntEnum):
    WARNING = 1
    CRITICAL = 2


class ObjectState(Protocol):
    """What the engine needs per object; vision.track.pipeline.TrackRecord satisfies it."""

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


@dataclass(frozen=True)
class Hazard:
    kind: str  # "collision" (person-forklift pair) | "zone"
    key: tuple[Any, ...]  # identity used to merge the same hazard across frames
    severity: Severity
    track_ids: tuple[int, ...]
    frame: int
    t: float
    distance_m: float | None = None
    ttc_s: float | None = None
    zone: str | None = None
    reasons: tuple[str, ...] = ()  # stable rule names, e.g. "TTC < 2s"; numbers live above


@dataclass
class RiskConfig:
    pedestrian_class: str = "person"
    vehicle_class: str = "forklift"
    radius_m: dict[str, float] = field(default_factory=lambda: {"person": 0.3, "forklift": 1.2})
    vehicle_moving_speed: float = 0.5  # m/s, on the windowed mean speed below
    vehicle_speed_window_s: float = 0.5  # average speed over this window (kills jitter)
    vehicle_active_hold_s: float = 2.0  # stays 'active' this long after it last moved
    graph_radius_m: float = 12.0  # pairs farther apart cannot collide within the horizon
    graph_k_max: int | None = 8
    ttc_warning_s: float = 2.0
    ttc_critical_s: float = 1.0
    min_closing_speed: float = 0.3  # m/s; slower approaches are not TTC hazards
    proximity_warning_m: float = 3.0  # centre distance to a moving forklift
    proximity_critical_m: float = 1.8
    operator_containment: float = 0.8  # person box this much inside a forklift box ...
    operator_min_ratio: float = 0.8  # ... in this fraction of its frames ...
    operator_min_frames: int = 15  # ... seen at least this many frames = the driver, if also ...
    operator_max_seat_m: float = 3.0  # a new person further from the forklift is no driver
    operator_max_drift_m: float = 0.5  # ... keeping their distance to it (or half its travel)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> RiskConfig:
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown risk config keys: {sorted(unknown)}")
        return cls(**d)


class RiskEngine:
    def __init__(self, config: RiskConfig | None = None, zones: Sequence[Zone] = ()) -> None:
        self.cfg = config or RiskConfig()
        self.zones = list(zones)
        self._last_moving: dict[int, float] = {}  # vehicle id -> last time it was moving
        self._speeds: dict[int, deque[tuple[float, float]]] = {}  # vehicle id -> (t, speed)
        self._contained: dict[int, list[int]] = {}  # person id -> [frames inside, frames seen]
        # person id -> latest (t, offset x, offset y, forklift speed) while inside its box
        self._moves_along: dict[int, deque[tuple[float, float, float, float]]] = {}
        self._rode: set[int] = set()  # persons who rode a moving forklift for a full window
        self._on_foot: set[int] = set()  # persons seen inside a forklift's box but not riding it
        self.last_operators: set[int] = set()  # operators found by the latest evaluate()
        self.last_active: set[int] = set()  # active vehicles found by the latest evaluate()

    def evaluate(self, objects: Sequence[ObjectState]) -> list[Hazard]:
        """Hazards for one frame. `objects` must all belong to the same frame."""
        if not objects:
            self.last_operators, self.last_active = set(), set()
            return []
        operators = self.operator_ids(objects)
        self.last_operators = operators
        objs = [o for o in objects if o.track_id not in operators]
        active = self.last_active = self._update_active_vehicles(objs)
        hazards = self._pair_hazards(objs, active) + self._zone_hazards(objs, active)
        return sorted(hazards, key=lambda h: (-h.severity, h.key))

    # ------------------------------------------------------------------ rules

    def operator_ids(self, objects: Sequence[ObjectState]) -> set[int]:
        """Persons judged to be forklift drivers (stateful: call once per frame).

        A driver's box is inside the forklift's box AND the driver moves with the forklift. The
        box alone is not enough: a worker standing in front of a forklift is inside its box too.
        """
        cfg = self.cfg
        vehicles = [o for o in objects if o.cls == cfg.vehicle_class]
        out = set()
        for p in objects:
            if p.cls != cfg.pedestrian_class:
                continue
            c = self._contained.setdefault(p.track_id, [0, 0])
            along = self._moves_along.setdefault(
                p.track_id, deque(maxlen=max(1, cfg.operator_min_frames))
            )
            c[1] += 1
            inside = max(vehicles, key=lambda v: _containment(p, v), default=None)
            if inside and _containment(p, inside) >= cfg.operator_containment:
                c[0] += 1
                along.append((p.t, p.x_m - inside.x_m, p.y_m - inside.y_m, inside.speed))
            if not along or c[0] < cfg.operator_min_ratio * c[1]:
                continue
            speed = sum(a[3] for a in along) / len(along)
            moving = speed >= cfg.vehicle_moving_speed
            proof = moving and len(along) == along.maxlen  # a full window of driving to judge by
            if p.track_id in self._rode:
                slack = 2 * cfg.operator_max_drift_m  # a proven driver: do not flip on noise
            else:
                slack = 0.0 if proof else cfg.operator_max_drift_m
            travel = speed * (along[-1][0] - along[0][0])
            if _drift(along) > max(slack, 0.5 * travel):
                self._rode.discard(p.track_id)
                if proof:
                    self._on_foot.add(p.track_id)
                continue
            if proof:
                self._rode.add(p.track_id)
                self._on_foot.discard(p.track_id)
            if p.track_id in self._on_foot:
                continue  # standing next to a stopped forklift is not riding it
            # Seen long enough, or too new to be sure but already at the seat of a moving forklift.
            near = math.hypot(*along[-1][1:3]) <= cfg.operator_max_seat_m
            if c[1] >= cfg.operator_min_frames or (moving and near):
                out.add(p.track_id)
        live = {o.track_id for o in objects}
        if len(self._contained) > 4 * max(len(live), 50):  # bounded memory
            self._contained = {k: v for k, v in self._contained.items() if k in live}
            self._moves_along = {k: v for k, v in self._moves_along.items() if k in live}
            self._rode &= live
            self._on_foot &= live
        return out

    def _update_active_vehicles(self, objs: Sequence[ObjectState]) -> set[int]:
        cfg = self.cfg
        t = objs[0].t if objs else 0.0
        for o in objs:
            if o.cls != cfg.vehicle_class:
                continue
            hist = self._speeds.setdefault(o.track_id, deque())
            hist.append((o.t, o.speed))
            while len(hist) > 1 and hist[0][0] <= o.t - cfg.vehicle_speed_window_s:
                hist.popleft()  # always keep the newest sample
            mean_speed = sum(sp for _, sp in hist) / len(hist)
            enough = len(hist) >= MIN_SPEED_SAMPLES or cfg.vehicle_speed_window_s <= 0
            if enough and mean_speed >= cfg.vehicle_moving_speed:
                self._last_moving[o.track_id] = o.t
        hold = cfg.vehicle_active_hold_s
        stale = [k for k, v in self._speeds.items() if t - v[-1][0] > 10 * hold + 10]
        for tid in stale:  # bounded memory
            self._speeds.pop(tid, None)
            self._last_moving.pop(tid, None)
        return {
            o.track_id
            for o in objs
            if o.cls == cfg.vehicle_class
            and o.t - self._last_moving.get(o.track_id, -math.inf) <= hold
        }

    def _pair_hazards(self, objs: Sequence[ObjectState], active: set[int]) -> list[Hazard]:
        cfg = self.cfg
        if len(objs) < 2:
            return []
        xy = np.array([[o.x_m, o.y_m] for o in objs])
        edges = radius_graph(xy, cfg.graph_radius_m, cfg.graph_k_max)
        pairs = bipartite_edges(
            edges, [o.cls for o in objs], cfg.vehicle_class, cfg.pedestrian_class
        )
        out = []
        for iv, ip in pairs:
            v, p = objs[iv], objs[ip]
            if v.track_id not in active:
                continue
            radius = cfg.radius_m.get(v.cls, 1.0) + cfg.radius_m.get(p.cls, 0.3)
            enc = encounter((v.x_m, v.y_m), (v.vx, v.vy), (p.x_m, p.y_m), (p.vx, p.vy), radius)
            severity, reasons = None, []
            if enc.closing_speed >= cfg.min_closing_speed and enc.ttc_s < cfg.ttc_warning_s:
                s = Severity.CRITICAL if enc.ttc_s < cfg.ttc_critical_s else Severity.WARNING
                limit = cfg.ttc_critical_s if s == Severity.CRITICAL else cfg.ttc_warning_s
                severity, reasons = s, [f"TTC < {limit:g}s"]
            if enc.distance_m < cfg.proximity_warning_m:
                s = (
                    Severity.CRITICAL
                    if enc.distance_m < cfg.proximity_critical_m
                    else Severity.WARNING
                )
                severity = s if severity is None else max(severity, s)
                limit = (
                    cfg.proximity_critical_m if s == Severity.CRITICAL else cfg.proximity_warning_m
                )
                reasons.append(f"within {limit:g}m of active {v.cls}")
            if severity is None:
                continue
            out.append(
                Hazard(
                    kind="collision",
                    key=("collision", v.track_id, p.track_id),
                    severity=severity,
                    track_ids=(v.track_id, p.track_id),
                    frame=p.frame,
                    t=p.t,
                    distance_m=enc.distance_m,
                    ttc_s=enc.ttc_s if math.isfinite(enc.ttc_s) else None,
                    reasons=tuple(reasons),
                )
            )
        return out

    def _zone_hazards(self, objs: Sequence[ObjectState], active: set[int]) -> list[Hazard]:
        cfg = self.cfg
        if not self.zones or not objs:
            return []
        xy = np.array([[o.x_m, o.y_m] for o in objs])
        out = []
        for zone in self.zones:
            inside = zone.contains(xy)
            vehicle_inside = any(inside[i] and o.track_id in active for i, o in enumerate(objs))
            for i, o in enumerate(objs):
                if not inside[i] or o.cls not in zone.forbidden:
                    continue
                severity = Severity.CRITICAL if vehicle_inside else Severity.WARNING
                reasons = [f"{o.cls} in {zone.name}"]
                if vehicle_inside:
                    reasons.append(f"active {cfg.vehicle_class} in zone")
                out.append(
                    Hazard(
                        kind="zone",
                        key=("zone", zone.name, o.track_id),
                        severity=severity,
                        track_ids=(o.track_id,),
                        frame=o.frame,
                        t=o.t,
                        zone=zone.name,
                        reasons=tuple(reasons),
                    )
                )
        return out


def _containment(inner: ObjectState, outer: ObjectState) -> float:
    """Fraction of `inner`'s box area that lies inside `outer`'s box."""
    w = min(inner.x2, outer.x2) - max(inner.x1, outer.x1)
    h = min(inner.y2, outer.y2) - max(inner.y1, outer.y1)
    area = (inner.x2 - inner.x1) * (inner.y2 - inner.y1)
    return 0.0 if w <= 0 or h <= 0 or area <= 0 else (w * h) / area


def _drift(offsets: Sequence[tuple[float, float, float, float]]) -> float:
    """How far (m) a person moved relative to the forklift over (t, dx, dy, speed) samples.

    Slope of a least-squares line times the time span. Positions are used rather than speeds,
    which are unreliable in a track's first second - exactly when this matters.
    """
    if len(offsets) < 3:
        return 0.0
    a = np.array(offsets)
    t = a[:, 0] - a[:, 0].mean()
    var = float(t @ t)
    return 0.0 if var == 0 else float(np.hypot(*(t @ a[:, 1:3] / var)) * (a[-1, 0] - a[0, 0]))


# ---------------------------------------------------------------------- alerts


@dataclass
class Alert:
    id: int
    kind: str
    key: tuple[Any, ...]
    track_ids: tuple[int, ...]
    zone: str | None
    start_t: float
    start_frame: int
    last_t: float
    last_frame: int
    severity: Severity
    min_ttc_s: float | None
    min_distance_m: float | None
    reasons: list[str]
    closed: bool = False

    @property
    def duration_s(self) -> float:
        return self.last_t - self.start_t

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "severity": self.severity.name,
            "track_ids": list(self.track_ids),
            "zone": self.zone,
            "start_t": round(self.start_t, 3),
            "end_t": round(self.last_t, 3),
            "start_frame": self.start_frame,
            "end_frame": self.last_frame,
            "duration_s": round(self.duration_s, 3),
            "min_ttc_s": None if self.min_ttc_s is None else round(self.min_ttc_s, 3),
            "min_distance_m": None
            if self.min_distance_m is None
            else round(self.min_distance_m, 3),
            "reasons": self.reasons,
        }


@dataclass(frozen=True)
class AlertEvent:
    type: str  # "opened" | "escalated" | "closed"
    alert: Alert
    t: float


def _min_opt(a: float | None, b: float | None) -> float | None:
    vals = [v for v in (a, b) if v is not None]
    return min(vals) if vals else None


class AlertManager:
    def __init__(
        self, open_after_s: float = 0.3, close_after_s: float = 1.0, pending_gap_s: float = 0.3
    ) -> None:
        self.open_after_s = open_after_s
        self.close_after_s = close_after_s
        self.pending_gap_s = pending_gap_s
        self.alerts: list[Alert] = []
        self._active: dict[tuple[Any, ...], Alert] = {}
        self._pending: dict[tuple[Any, ...], list[float]] = {}  # key -> [first_t, last_t]

    @property
    def active(self) -> list[Alert]:
        return list(self._active.values())

    def update(self, t: float, frame: int, hazards: Sequence[Hazard]) -> list[AlertEvent]:
        events: list[AlertEvent] = []
        present = {h.key: h for h in hazards}
        for key, h in present.items():
            alert = self._active.get(key)
            if alert is not None:
                self._touch(alert, h, t, frame, events)
                continue
            span = self._pending.get(key)
            if span is None or t - span[1] > self.pending_gap_s + 1e-9:
                span = self._pending[key] = [t, t]  # new (or stale) candidate: restart
            span[1] = t
            if t - span[0] >= self.open_after_s - 1e-9:
                del self._pending[key]
                events.append(AlertEvent("opened", self._open(h, span[0], t, frame), t))
        for key, (_, last) in list(self._pending.items()):  # flicker: gone too long -> drop
            if key not in present and t - last > self.pending_gap_s + 1e-9:
                del self._pending[key]
        for key, alert in list(self._active.items()):
            if key not in present and t - alert.last_t >= self.close_after_s - 1e-9:
                events.append(AlertEvent("closed", self._close(key), t))
        return events

    def flush(self, t: float) -> list[AlertEvent]:
        """Close every active alert (end of video / shutdown)."""
        return [AlertEvent("closed", self._close(k), t) for k in list(self._active)]

    def _open(self, h: Hazard, first_t: float, t: float, frame: int) -> Alert:
        alert = Alert(
            id=len(self.alerts) + 1,
            kind=h.kind,
            key=h.key,
            track_ids=h.track_ids,
            zone=h.zone,
            start_t=first_t,
            start_frame=frame,
            last_t=t,
            last_frame=frame,
            severity=h.severity,
            min_ttc_s=h.ttc_s,
            min_distance_m=h.distance_m,
            reasons=list(h.reasons),
        )
        self.alerts.append(alert)
        self._active[h.key] = alert
        return alert

    def _touch(
        self, alert: Alert, h: Hazard, t: float, frame: int, events: list[AlertEvent]
    ) -> None:
        alert.last_t, alert.last_frame = t, frame
        alert.min_ttc_s = _min_opt(alert.min_ttc_s, h.ttc_s)
        alert.min_distance_m = _min_opt(alert.min_distance_m, h.distance_m)
        for r in h.reasons:
            if r not in alert.reasons:
                alert.reasons.append(r)
        if h.severity > alert.severity:
            alert.severity = h.severity
            events.append(AlertEvent("escalated", alert, t))

    def _close(self, key: tuple[Any, ...]) -> Alert:
        alert = self._active.pop(key)
        alert.closed = True
        return alert
