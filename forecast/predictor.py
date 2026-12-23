"""Online forecasting: feed tracked objects frame by frame, get 3 s futures and early warnings.

    Forecaster      keeps 2 s of history per track, runs the GAT+GRU 5 times per second
    ForecastMonitor turns futures into debounced alerts (source = "forecast")

A track younger than 2 s has too little history for the network, so it gets the
constant-velocity path instead: a new worker is never invisible to the forecast.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from forecast.data import CLASSES
from forecast.model import GatGru, load_model
from risk.engine import AlertEvent, AlertManager, Hazard, ObjectState, Severity

Futures = dict[int, NDArray[np.float32]]  # track id -> (pred_steps, 2) floor meters


class Forecaster:
    def __init__(self, model: GatGru, max_gap_s: float = 0.5) -> None:
        self.model = model.eval()
        self.cfg = model.cfg
        self.max_gap_s = max_gap_s
        self._hist: dict[int, deque[tuple[float, float, float]]] = {}
        self._last_t = -math.inf
        self._futures: Futures = {}

    @classmethod
    def from_file(cls, path: str | Path) -> Forecaster:
        return cls(load_model(path))

    @property
    def horizon_s(self) -> float:
        return self.cfg.dt_s * self.cfg.pred_steps

    def update(self, t: float, objects: Sequence[ObjectState]) -> Futures:
        """Add one frame; returns the newest futures of the objects in this frame."""
        span = (self.cfg.obs_steps - 1) * self.cfg.dt_s
        for o in objects:
            if o.cls not in CLASSES or not (math.isfinite(o.x_m) and math.isfinite(o.y_m)):
                continue
            h = self._hist.setdefault(o.track_id, deque())
            if h and o.t - h[-1][0] > self.max_gap_s:
                h.clear()  # lost for a while: the old motion says nothing about now
            h.append((o.t, o.x_m, o.y_m))
            while len(h) > 1 and h[1][0] <= o.t - span:
                h.popleft()
        self._hist = {k: h for k, h in self._hist.items() if t - h[-1][0] <= self.max_gap_s}
        live = {o.track_id for o in objects}
        if t - self._last_t >= self.cfg.dt_s - 1e-6 or not live <= self._futures.keys():
            self._futures = self._predict(t, objects)
            self._last_t = t
        return {k: v for k, v in self._futures.items() if k in live}

    @torch.no_grad()
    def _predict(self, t: float, objects: Sequence[ObjectState]) -> Futures:
        cfg = self.cfg
        grid = t - np.arange(cfg.obs_steps - 1, -1, -1) * cfg.dt_s
        out: Futures = {}
        ids, obs, cls = [], [], []
        steps = np.arange(1, cfg.pred_steps + 1)[:, None] * cfg.dt_s
        for o in objects:
            h = self._hist.get(o.track_id)
            if h is None:
                continue
            p = np.array(h)
            if p[0, 0] <= grid[0] + 1e-6:
                ids.append(o.track_id)
                cls.append(CLASSES.index(o.cls))
                obs.append(np.stack([np.interp(grid, p[:, 0], p[:, k]) for k in (1, 2)], axis=1))
            else:
                v = np.nan_to_num([o.vx, o.vy])
                out[o.track_id] = (np.array([o.x_m, o.y_m]) + v * steps).astype(np.float32)
        if ids:
            pred = self.model(
                torch.tensor(np.array(obs), dtype=torch.float32)[None],
                torch.tensor(cls)[None],
                torch.ones(1, len(ids), dtype=torch.bool),
            )[0].numpy()
            out.update(zip(ids, pred, strict=True))
        return out


@dataclass(frozen=True)
class MonitorConfig:
    vehicle_class: str = "forklift"
    pedestrian_class: str = "person"
    warning_distance_m: float = 2.0
    critical_distance_m: float = 1.5
    open_after_s: float = 0.4
    close_after_s: float = 1.0

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MonitorConfig:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def predicted_hazards(
    objects: Sequence[ObjectState],
    futures: Futures,
    active_vehicles: set[int],
    operators: set[int],
    cfg: MonitorConfig,
    dt_s: float,
) -> list[Hazard]:
    """Person-forklift pairs whose *predicted* paths come too close within the horizon."""
    out = []
    vehicles = [o for o in objects if o.cls == cfg.vehicle_class and o.track_id in active_vehicles]
    for v in vehicles:
        for p in objects:
            if p.cls != cfg.pedestrian_class or p.track_id in operators:
                continue
            if v.track_id not in futures or p.track_id not in futures:
                continue
            gap = np.linalg.norm(futures[v.track_id] - futures[p.track_id], axis=1)
            close = np.flatnonzero(gap < cfg.warning_distance_m)
            if not len(close):
                continue
            contact = np.flatnonzero(gap < cfg.critical_distance_m)
            first = contact[0] if len(contact) else close[0]
            limit = cfg.critical_distance_m if len(contact) else cfg.warning_distance_m
            out.append(
                Hazard(
                    kind="collision",
                    key=("forecast", v.track_id, p.track_id),
                    severity=Severity.CRITICAL if len(contact) else Severity.WARNING,
                    track_ids=(v.track_id, p.track_id),
                    frame=p.frame,
                    t=p.t,
                    distance_m=float(gap.min()),
                    ttc_s=float((first + 1) * dt_s),
                    reasons=(f"predicted within {limit:g}m of {v.cls}",),
                )
            )
    return out


class ForecastMonitor:
    def __init__(self, forecaster: Forecaster, cfg: MonitorConfig | None = None) -> None:
        self.forecaster = forecaster
        self.cfg = cfg or MonitorConfig()
        self.manager = AlertManager(self.cfg.open_after_s, self.cfg.close_after_s)

    @property
    def horizon_s(self) -> float:
        return self.forecaster.horizon_s

    def step(
        self,
        t: float,
        frame: int,
        objects: Sequence[ObjectState],
        active_vehicles: set[int],
        operators: set[int],
    ) -> tuple[Futures, list[AlertEvent]]:
        futures = self.forecaster.update(t, objects)
        hazards = predicted_hazards(
            objects, futures, active_vehicles, operators, self.cfg, self.forecaster.cfg.dt_s
        )
        return futures, self.manager.update(t, frame, hazards)

    def flush(self, t: float) -> list[AlertEvent]:
        return self.manager.flush(t)


def build_monitor(cfg: Mapping[str, Any], project_root: Path) -> ForecastMonitor:
    """From configs/forecast.yaml. Raises FileNotFoundError if the model is not trained yet."""
    path = Path(cfg["output"]["weights"])
    path = path if path.is_absolute() else project_root / path
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run python -m forecast.train")
    return ForecastMonitor(Forecaster.from_file(path), MonitorConfig.from_dict(cfg["predict"]))
