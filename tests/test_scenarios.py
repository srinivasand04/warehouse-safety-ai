"""Every simulated scenario must raise exactly the alerts it is supposed to, and no others."""

from __future__ import annotations

import importlib.util
import sys

import pytest

from api.replay import build_engine, iter_run, load_tracks
from core.config import PROJECT_ROOT, load_yaml
from forecast.model import GatGru, ModelConfig
from forecast.predictor import Forecaster, ForecastMonitor
from risk.engine import RiskEngine

_spec = importlib.util.spec_from_file_location(
    "scenarios", PROJECT_ROOT / "scripts" / "make_scenario.py"
)
assert _spec and _spec.loader
ms = sys.modules["scenarios"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ms)


def _run(name, tmp_path):
    # An untrained model = constant velocity, so this needs no weights and runs in CI.
    monitor = ForecastMonitor(Forecaster(GatGru(ModelConfig())))
    return ms.run_scenario(name, ms.write_scenario(name, tmp_path / "tracks.csv"), monitor)


@pytest.mark.parametrize("name", ms.SCENARIOS)
def test_scenario_raises_exactly_the_expected_alerts(name: str, tmp_path) -> None:
    rule, early = _run(name, tmp_path)
    assert rule == ms.SCENARIOS[name].rule_alerts
    assert early == ms.SCENARIOS[name].forecast_pairs


def test_scenarios_can_fail(tmp_path, monkeypatch) -> None:
    """Without the driver rule, the driver must set off an alert: the check is not blind."""
    monkeypatch.setattr(RiskEngine, "operator_ids", lambda self, objects: set())
    rule, _ = _run("driver_moving", tmp_path)
    assert ("collision", "CRITICAL", (1, 2)) in rule


@pytest.mark.parametrize(
    ("name", "driver_ids"), [("driver_moving", {2}), ("driver", {2}), ("worker_in_path", set())]
)
def test_only_the_driver_is_drawn_as_driver(name: str, driver_ids: set[int], tmp_path) -> None:
    engine, manager = build_engine(load_yaml("configs/risk.yaml"))
    tracks = load_tracks(ms.write_scenario(name, tmp_path / "tracks.csv"))
    seen: set[int] = set()
    for _ in iter_run(tracks, engine, manager, "cam", "r"):
        seen |= engine.last_operators
    assert seen == driver_ids  # over the whole scenario, also after the forklift stops


def test_dashboard_knows_every_scenario() -> None:
    cameras = load_yaml("configs/stream.yaml")["cameras"]
    for sc in ms.SCENARIOS.values():
        cam = cameras[sc.camera_id]
        assert cam["expected"], sc.camera_id
        # The dashboard's check must want the same alerts as this test.
        want = cam["expected_alerts"]
        rules = [a for a in want if a["source"] == "rule"]
        rule = {(a["kind"], a["severity"], tuple(a["track_ids"])) for a in rules}
        early = {tuple(a["track_ids"]) for a in want if a["source"] == "forecast"}
        assert (rule, early) == (sc.rule_alerts, sc.forecast_pairs), sc.camera_id
    assert len({s.camera_id for s in ms.SCENARIOS.values()}) == len(ms.SCENARIOS)
