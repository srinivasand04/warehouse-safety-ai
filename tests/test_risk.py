from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest

from risk.engine import AlertManager, RiskConfig, RiskEngine, Severity
from risk.graph import bipartite_edges, radius_graph
from risk.ttc import encounter
from risk.zones import Zone, load_zones, points_in_polygon

# ------------------------------------------------------------------ graph


def test_radius_graph_links_only_close_points() -> None:
    xy = [[0, 0], [1, 0], [5, 0], [5.5, 0]]
    assert radius_graph(xy, 2.0).tolist() == [[0, 1], [2, 3]]
    assert len(radius_graph(xy, 10.0)) == 6
    assert radius_graph([[0, 0]], 5.0).shape == (0, 2)


def test_knn_cap_bounds_edges_but_keeps_nearest() -> None:
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 3, size=(30, 2))  # dense crowd: full graph has 435 edges
    capped = radius_graph(xy, 10.0, k_max=3)
    assert len(capped) < 30 * 3  # bounded by n * k
    # every node keeps its single nearest neighbour
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(30) * 1e9
    nearest = {tuple(sorted((i, int(d[i].argmin())))) for i in range(30)}
    assert nearest <= {tuple(e) for e in capped.tolist()}


def test_bipartite_edges_orient_vehicle_first() -> None:
    edges = np.array([[0, 1], [1, 2], [0, 2]])
    cls = ["person", "forklift", "person"]
    assert bipartite_edges(edges, cls, "forklift", "person").tolist() == [[1, 0], [1, 2]]


# ------------------------------------------------------------------ TTC


def test_head_on_ttc() -> None:
    # 10 m apart, closing at 2 + 3 = 5 m/s, discs touch at gap 1 m -> (10 - 1) / 5
    e = encounter((0, 0), (2, 0), (10, 0), (-3, 0), radius_m=1.0)
    assert e.ttc_s == pytest.approx(1.8)
    assert e.closing_speed == pytest.approx(5.0)
    assert e.cpa_distance_m == pytest.approx(0.0, abs=1e-9)


def test_crossing_paths_miss() -> None:
    # Person walks along y = 3 while forklift drives along x: closest gap 3 m, radius 1.5
    e = encounter((0, 0), (2, 0), (-6, 3), (2, 0), radius_m=1.5)  # parallel, same speed
    assert math.isinf(e.ttc_s)
    e = encounter((0, 0), (0, 0), (-5, 3), (2, 0), radius_m=1.5)  # passes 3 m away
    assert math.isinf(e.ttc_s) and e.cpa_distance_m == pytest.approx(3.0)
    assert e.cpa_time_s == pytest.approx(2.5)


def test_moving_apart_and_overlap() -> None:
    assert math.isinf(encounter((0, 0), (-1, 0), (5, 0), (1, 0), 1.0).ttc_s)
    assert encounter((0, 0), (0, 0), (0.5, 0), (0, 0), 1.0).ttc_s == 0.0


# ------------------------------------------------------------------ zones


def test_point_in_polygon_concave() -> None:
    l_shape = [[0, 0], [4, 0], [4, 1], [1, 1], [1, 4], [0, 4]]
    pts = [[0.5, 0.5], [3, 0.5], [0.5, 3], [3, 3], [5, 0.5]]
    assert points_in_polygon(pts, l_shape).tolist() == [True, True, True, False, False]


def test_zone_validation() -> None:
    with pytest.raises(ValueError):
        Zone.from_dict({"name": "bad", "polygon": [[0, 0], [1, 1]]})
    (z,) = load_zones([{"name": "dock", "polygon": [[0, 0], [2, 0], [2, 2]]}])
    assert z.forbidden == {"person"}


# ------------------------------------------------------------------ engine

INSTANT = {"vehicle_speed_window_s": 0.0}  # single-frame tests: moving at once


@dataclass
class Obj:
    track_id: int
    cls: str
    x_m: float
    y_m: float
    vx: float = 0.0
    vy: float = 0.0
    frame: int = 0
    t: float = 0.0
    box: tuple[float, float, float, float] = (0, 0, 10, 10)

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    x1 = property(lambda s: s.box[0])
    y1 = property(lambda s: s.box[1])
    x2 = property(lambda s: s.box[2])
    y2 = property(lambda s: s.box[3])


def test_forklift_approaching_person_is_critical() -> None:
    eng = RiskEngine(RiskConfig(**INSTANT))
    fk = Obj(1, "forklift", 0, 0, vx=3.0, box=(0, 0, 200, 200))
    p = Obj(2, "person", 4.0, 0, box=(300, 0, 340, 100))
    (h,) = eng.evaluate([fk, p])
    # radius 1.2 + 0.3 = 1.5: TTC = (4 - 1.5) / 3 = 0.83 s < 1 s
    assert h.severity == Severity.CRITICAL and h.ttc_s == pytest.approx(2.5 / 3)
    assert h.track_ids == (1, 2)


def test_parked_forklift_and_far_people_are_safe() -> None:
    eng = RiskEngine()
    objs = [
        Obj(1, "forklift", 0, 0, box=(0, 0, 200, 200)),  # parked
        Obj(2, "person", 1.0, 0, vx=0.1, box=(300, 0, 340, 100)),  # beside it, still
        Obj(3, "person", 30.0, 0, vx=-2.0, box=(400, 0, 440, 100)),  # far: outside graph
        Obj(4, "person", 1.0, 1.0, box=(500, 0, 540, 100)),  # person-person: ignored
    ]
    assert eng.evaluate(objs) == []


def test_person_near_moving_forklift_without_closing() -> None:
    eng = RiskEngine(RiskConfig(proximity_warning_m=3.0, proximity_critical_m=1.8, **INSTANT))
    fk = Obj(1, "forklift", 0, 0, vy=1.0, box=(0, 0, 200, 200))  # driving past
    p = Obj(2, "person", 2.5, 0, vy=1.0, box=(300, 0, 340, 100))  # walking alongside
    (h,) = eng.evaluate([fk, p])
    assert h.severity == Severity.WARNING and h.ttc_s is None
    assert h.reasons == ("within 3m of active forklift",)


def test_person_walking_into_parked_forklift_is_not_a_collision() -> None:
    fk = Obj(1, "forklift", 0, 0, box=(0, 0, 200, 200))  # parked
    p = Obj(2, "person", 3.0, 0, vx=-1.5, box=(300, 0, 340, 100))  # TTC would be 1 s
    assert RiskEngine().evaluate([fk, p]) == []


def test_speed_jitter_does_not_activate_parked_forklift() -> None:
    eng = RiskEngine(RiskConfig(vehicle_speed_window_s=0.5))
    p = Obj(2, "person", 1.0, 0, box=(300, 0, 340, 100))
    for i in range(30):  # one-frame 0.6 m/s spikes every 5 frames: estimation noise
        fk = Obj(1, "forklift", 0, 0, vx=0.6 if i % 5 == 0 else 0.0, t=i / 15, box=(0, 0, 9, 9))
        p.t = fk.t
        assert eng.evaluate([fk, p]) == []


def test_forklift_that_just_braked_stays_active() -> None:
    eng = RiskEngine(RiskConfig(vehicle_active_hold_s=2.0, vehicle_speed_window_s=0.0))
    p = Obj(2, "person", 1.0, 0, box=(300, 0, 340, 100))
    moving = Obj(1, "forklift", 0, 0, vx=1.5, t=0.0, box=(0, 0, 200, 200))
    assert eng.evaluate([moving, p])  # moving -> hazard
    stopped = Obj(1, "forklift", 0, 0, t=1.5, box=(0, 0, 200, 200))
    p.t = 1.5
    assert eng.evaluate([stopped, p])[0].severity == Severity.CRITICAL  # just braked: near-miss
    stopped.t = p.t = 4.0
    assert eng.evaluate([stopped, p]) == []  # parked for > 2 s


def test_operator_inside_forklift_is_ignored() -> None:
    eng = RiskEngine(RiskConfig(operator_min_frames=5))
    fk = Obj(1, "forklift", 0, 0, vx=2.0, box=(100, 100, 400, 400))
    driver = Obj(2, "person", 0.3, 0, vx=2.0, box=(200, 120, 280, 300))  # rides inside its box
    passer = Obj(3, "person", 5.0, 0, box=(200, 120, 280, 300))  # briefly behind it
    for i in range(10):
        fk.t = driver.t = passer.t = i / 15
        passer.box = (200, 120, 280, 300) if i < 2 else (500, 120, 580, 300)
        hazards = eng.evaluate([fk, driver, passer])
        assert 2 in eng.last_operators, i  # from the first frame, or it raises a false alert
    assert eng.last_operators == {2}
    assert all(2 not in h.track_ids for h in hazards)


def _ride(v_fork, v_person, seed: int, sigma: float = 0.05, x_person: float = 0.1) -> list:
    """Alerts for a person whose box is inside the forklift's, with noisy tracked positions."""
    from vision.track.kinematics import KinematicsEstimator

    rng, kin = np.random.default_rng(seed), KinematicsEstimator()
    eng, mgr = RiskEngine(), AlertManager()
    x = {1: 0.0, 2: x_person}
    for i in range(75):  # 5 s at 15 fps, starting in full motion
        t, objs = i / 15, []
        for tid, cls, v in ((1, "forklift", v_fork(t)), (2, "person", v_person(t))):
            x[tid] += v / 15
            s = kin.update(tid, t, x[tid] + rng.normal(0, sigma), rng.normal(0, sigma), cls=cls)
            box = (100, 100, 400, 400) if tid == 1 else (200, 120, 280, 300)
            objs.append(Obj(tid, cls, s.x, s.y, vx=s.vx, vy=s.vy, t=t, box=box))
        mgr.update(t, i, eng.evaluate(objs))
    return mgr.alerts


@pytest.mark.parametrize("seed", range(40))
def test_driver_and_worker_are_told_apart_with_noisy_tracks(seed: int) -> None:
    def cruise(t: float) -> float:
        return 1.5

    def stop_and_go(t: float) -> float:
        return 1.5 if t < 2 or t > 3.5 else 0.0

    def still(t: float) -> float:
        return 0.0

    def starts(t: float) -> float:
        return 1.5 if t > 2 else 0.0

    assert not _ride(cruise, cruise, seed)
    assert not _ride(stop_and_go, stop_and_go, seed)
    # A slow forklift creeping up on a worker is no excuse.
    creep = _ride(lambda t: 0.7, still, seed, x_person=3.5)
    assert any(a.severity == Severity.CRITICAL for a in creep)
    # The driver gets off and walks ahead; the forklift then drives at them.
    alerts = _ride(
        lambda t: 1.5 if t < 2 or t > 3.5 else 0.0, lambda t: 1.5 if t < 3.5 else 0.0, seed
    )
    assert any(a.severity == Severity.CRITICAL for a in alerts)
    # Same boxes, but the person does not move along: a worker in the way.
    assert any(a.severity == Severity.CRITICAL for a in _ride(cruise, still, seed, x_person=6.0))
    assert any(a.severity == Severity.CRITICAL for a in _ride(starts, still, seed, x_person=4.0))


def test_zone_rules() -> None:
    zone = Zone.from_dict({"name": "dock", "polygon": [[0, 0], [5, 0], [5, 5], [0, 5]]})
    eng = RiskEngine(RiskConfig(**INSTANT), zones=[zone])
    p = Obj(2, "person", 1, 1, box=(300, 0, 340, 100))
    (h,) = eng.evaluate([p])
    assert h.kind == "zone" and h.severity == Severity.WARNING and h.zone == "dock"
    fk = Obj(1, "forklift", 4, 4, vy=1.0, box=(0, 0, 200, 200))  # moving, in zone, > 3 m away
    hz = [h for h in eng.evaluate([p, fk]) if h.kind == "zone"]
    assert hz[0].severity == Severity.CRITICAL


# ------------------------------------------------------------------ alerts


def _hz(eng: RiskEngine, t: float, dist: float):
    fk = Obj(1, "forklift", 0, 0, vx=1.0, t=t, box=(0, 0, 200, 200))
    p = Obj(2, "person", dist, 0.0, t=t, box=(300, 0, 340, 100))
    return eng.evaluate([fk, p])


def test_alert_debounce_open_escalate_close() -> None:
    eng, mgr = RiskEngine(RiskConfig(**INSTANT)), AlertManager(open_after_s=0.3, close_after_s=1.0)
    dt = 0.1
    events = []
    # one-frame flicker: never opens
    events += mgr.update(0.0, 0, _hz(eng, 0.0, 2.5))
    events += mgr.update(dt, 1, [])
    assert events == [] and mgr.alerts == []
    # persistent warning -> opens after 0.3 s, escalates when closer, survives a dropout
    t = 1.0
    for i in range(5):
        events += mgr.update(t + i * dt, 10 + i, _hz(eng, t, 2.5))
    assert [e.type for e in events] == ["opened"]
    events += mgr.update(1.5, 15, [])  # one missed frame: still active
    events += mgr.update(1.6, 16, _hz(eng, 1.6, 1.0))
    assert [e.type for e in events] == ["opened", "escalated"]
    (alert,) = mgr.alerts
    assert alert.severity == Severity.CRITICAL and alert.min_distance_m == pytest.approx(1.0)
    events += mgr.update(2.0, 20, [])
    events += mgr.update(2.7, 27, [])
    assert events[-1].type == "closed" and alert.closed
    assert alert.to_dict()["duration_s"] == pytest.approx(0.6)


def test_pending_tolerates_short_detection_gaps() -> None:
    eng, mgr = RiskEngine(RiskConfig(**INSTANT)), AlertManager(open_after_s=0.3, pending_gap_s=0.2)
    mgr.update(0.0, 0, _hz(eng, 0.0, 2.5))
    mgr.update(0.1, 1, [])  # person missed for one frame
    mgr.update(0.2, 2, _hz(eng, 0.2, 2.5))
    events = mgr.update(0.3, 3, _hz(eng, 0.3, 2.5))
    assert [e.type for e in events] == ["opened"]
    assert mgr.alerts[0].start_t == 0.0


def test_flush_closes_everything() -> None:
    eng, mgr = RiskEngine(RiskConfig(**INSTANT)), AlertManager(open_after_s=0.0)
    mgr.update(0.0, 0, _hz(eng, 0.0, 2.0))
    assert len(mgr.active) == 1
    assert [e.type for e in mgr.flush(5.0)] == ["closed"] and mgr.active == []


def test_unknown_config_key_rejected() -> None:
    with pytest.raises(ValueError, match="unknown"):
        RiskConfig.from_dict({"ttc_warn": 2})
