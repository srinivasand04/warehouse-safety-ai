from __future__ import annotations

import asyncio
import importlib.util
import sys

import numpy as np
import pytest
import torch

from api.bus import InMemoryBus
from api.events import AlertMessage, TrackFrame
from api.replay import build_engine, iter_run, load_tracks, replay
from core.config import PROJECT_ROOT, load_yaml
from forecast.model import GatGru, ModelConfig, save_model
from forecast.predictor import Forecaster, ForecastMonitor, build_monitor

_spec = importlib.util.spec_from_file_location(
    "make_scenario", PROJECT_ROOT / "scripts" / "make_scenario.py"
)
assert _spec and _spec.loader
make_scenario = importlib.util.module_from_spec(_spec)
sys.modules["make_scenario"] = make_scenario  # dataclasses look their module up
_spec.loader.exec_module(make_scenario)


@pytest.fixture(scope="module")
def tracks(tmp_path_factory):
    path = tmp_path_factory.mktemp("sim") / "Sim_NearMiss" / "tracks.csv"
    make_scenario.main(["--out", str(path)])
    return load_tracks(path)


def _monitor() -> ForecastMonitor:
    return ForecastMonitor(Forecaster(GatGru(ModelConfig())))  # untrained = constant velocity


def _run(tracks, monitor):
    engine, manager = build_engine(load_yaml("configs/risk.yaml"))
    batches = iter_run(tracks, engine, manager, "Sim_NearMiss", "r1", monitor)
    topics = {"tracks": "t", "alerts": "a"}
    return asyncio.run(replay(batches, InMemoryBus(), topics, speed=0)), manager


def test_futures_cover_every_live_track_from_the_first_frame(tracks) -> None:
    f = Forecaster(GatGru(ModelConfig()))
    for frame, recs in list(tracks.items())[:60]:
        out = f.update(recs[0].t, recs)
        assert out.keys() == {r.track_id for r in recs}, frame
        assert all(v.shape == (15, 2) for v in out.values())


def test_history_restarts_after_a_long_gap(tracks) -> None:
    f = Forecaster(GatGru(ModelConfig()))
    recs = list(tracks.values())
    for r in recs[:45]:
        f.update(r[0].t, r)
    f.update(recs[120][0].t, recs[120])
    assert all(len(h) == 1 for h in f._hist.values())


def test_forecast_warns_before_the_rule_engine(tracks) -> None:
    stats, manager = _run(tracks, _monitor())
    early = [a for a in stats.alerts.values() if a.source == "forecast"]
    rule = [a for a in stats.alerts.values() if a.source == "rule" and a.kind == "collision"]
    pair = [1, 2]  # the forklift and the worker who steps in front of it
    assert {tuple(a.track_ids) for a in early} == {(1, 2)}  # nobody else is warned about
    t_early = min(a.start_t for a in early if a.track_ids == pair)
    t_rule = min(a.start_t for a in rule if a.track_ids == pair)
    assert t_early < t_rule
    assert all(a.horizon_s == pytest.approx(3.0) and ":f" in a.alert_id for a in early)
    assert len({a.alert_id for a in stats.alerts.values()}) == len(stats.alerts)


def test_replay_without_forecast_is_unchanged(tracks) -> None:
    engine, manager = build_engine(load_yaml("configs/risk.yaml"))
    events = [e for _, ev in iter_run(tracks, engine, manager, "c", "r") for e in ev]
    assert all(e.source == "rule" for e in events if isinstance(e, AlertMessage))
    assert all(o.future is None for e in events if isinstance(e, TrackFrame) for o in e.objects)


def test_track_frames_carry_the_forecast_path(tracks) -> None:
    engine, manager = build_engine(load_yaml("configs/risk.yaml"))
    batches = iter_run(tracks, engine, manager, "c", "r", _monitor())
    frames = [e for _, ev in batches for e in ev if isinstance(e, TrackFrame)]
    fut = next(o.future for o in frames[60].objects if o.track_id == 1)
    assert fut is not None and len(fut) == 15
    x_now = next(o.x_m for o in frames[60].objects if o.track_id == 1)
    assert fut[-1][0] - x_now == pytest.approx(2.2 * 3, abs=0.8)


def test_build_monitor_needs_trained_weights(tmp_path) -> None:
    cfg = {"output": {"weights": "m.pt"}, "predict": {"warning_distance_m": 2.5}}
    with pytest.raises(FileNotFoundError, match="forecast.train"):
        build_monitor(cfg, tmp_path)
    save_model(GatGru(ModelConfig(hidden=16, heads=2)), tmp_path / "m.pt")
    assert build_monitor(cfg, tmp_path).cfg.warning_distance_m == 2.5


def test_predictions_are_finite_with_nan_velocity(tracks) -> None:
    from dataclasses import replace

    f = Forecaster(GatGru(ModelConfig()))
    recs = [replace(r, vx=float("nan"), vy=float("nan")) for r in next(iter(tracks.values()))]
    with torch.no_grad():
        out = f.update(0.0, recs)
    assert all(np.isfinite(v).all() for v in out.values())
