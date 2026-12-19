from __future__ import annotations

import math

import numpy as np
import pytest

from vision.track.kinematics import KinematicsEstimator

FPS = 30


def _walk(kin: KinematicsEstimator, n: int, vx: float, vy: float = 0.0, tid: int = 1, **kw):
    s = None
    for i in range(n):
        t = i / FPS
        s = kin.update(tid, t, 2.0 + vx * t, 4.0 + vy * t, **kw)
    return s


def test_constant_velocity_is_recovered() -> None:
    s = _walk(KinematicsEstimator(), 60, vx=1.5)  # 2 s at 1.5 m/s
    assert s.speed == pytest.approx(1.5, abs=0.05)
    assert s.heading_deg == pytest.approx(0.0, abs=2.0)
    assert s.x == pytest.approx(2.0 + 1.5 * 59 / FPS, abs=0.05)


def test_heading_convention() -> None:
    s = _walk(KinematicsEstimator(), 45, vx=0.0, vy=-1.0)
    assert s.heading_deg == pytest.approx(-90.0, abs=2.0)


def test_noise_is_smoothed() -> None:
    """±10 cm jitter: frame differencing would give ~6 m/s spikes; the filter stays near 1."""
    rng = np.random.default_rng(0)
    kin = KinematicsEstimator(default_meas_std_m=0.06)
    speeds = []
    for i in range(90):
        t = i / FPS
        s = kin.update(1, t, t + rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1))
        speeds.append(s.speed)
    assert np.median(speeds[45:]) == pytest.approx(1.0, abs=0.2)
    assert max(speeds[45:]) < 1.8


def test_far_measurements_are_trusted_less() -> None:
    """Same 0.5 m blip: a 'far' (high-variance) measurement moves the estimate less."""

    def blip_effect(meas_std: float) -> float:
        kin = KinematicsEstimator(gate_chi2=1e9)
        cov = np.eye(2) * meas_std**2
        for i in range(30):
            s = kin.update(1, i / FPS, 0.0, 0.0, meas_cov=cov)
        s = kin.update(1, 30 / FPS, 0.0, 0.5, meas_cov=cov)
        return abs(s.y)

    assert blip_effect(0.40) < 0.7 * blip_effect(0.03)  # ~0.52x with the default accel_std


def test_stationary_has_no_heading() -> None:
    s = _walk(KinematicsEstimator(), 30, vx=0.0)
    assert s.speed < 0.05 and math.isnan(s.heading_deg)


def test_new_track_reports_zero_velocity() -> None:
    kin = KinematicsEstimator(min_updates_for_velocity=3)
    s = kin.update(1, 0.0, 1.0, 2.0)
    assert (s.x, s.y, s.speed) == (1.0, 2.0, 0.0)


def test_per_class_speed_limit() -> None:
    kin = KinematicsEstimator(max_speed_by_class={"person": 3.0}, gate_chi2=1e9)
    s = _walk(kin, 60, vx=4.5, cls="person")
    assert s.speed == pytest.approx(3.0, abs=1e-6)
    s = _walk(kin, 60, vx=4.5, tid=2, cls="forklift")  # falls back to max_speed=6
    assert s.speed == pytest.approx(4.5, abs=0.1)


def test_gap_restarts_track() -> None:
    kin = KinematicsEstimator(max_gap_s=0.5)
    _walk(kin, 10, vx=1.0)
    s = kin.update(1, 5.0, 100.0, 0.0)  # reappears far away 4.7 s later: no fake jump speed
    assert s.speed == 0.0 and s.x == 100.0


def test_occlusion_jump_is_rejected() -> None:
    """Legs hidden for 3 frames: the foot point jumps 4 m away along the camera ray."""
    kin = KinematicsEstimator()
    before = _walk(kin, 30, vx=1.2)
    for i in range(30, 33):
        s = kin.update(1, i / FPS, 2.0 + 1.2 * i / FPS, 0.0)  # bogus: y jumps 4 m
        assert s == before  # previous estimate kept
    s = kin.update(1, 33 / FPS, 2.0 + 1.2 * 33 / FPS, 4.0)  # legs visible again
    assert s.speed == pytest.approx(1.2, abs=0.15)
    assert kin.rejected_total == 3


def test_persistent_jump_reinitialises_track() -> None:
    kin = KinematicsEstimator(max_rejections=5)
    _walk(kin, 30, vx=0.0)
    for i in range(30, 40):  # object genuinely re-identified 10 m away
        s = kin.update(1, i / FPS, 12.0, 4.0)
    assert s.x == pytest.approx(12.0, abs=0.01)


def test_forget_drops_inactive_tracks() -> None:
    kin = KinematicsEstimator()
    kin.update(1, 0.0, 0.0, 0.0)
    kin.update(2, 0.0, 1.0, 1.0)
    kin.forget({2})
    assert set(kin._tracks) == {2}
