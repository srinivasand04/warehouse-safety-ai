from __future__ import annotations

import numpy as np

from vision.track.occlusion import OcclusionConfig, OcclusionGuard

BOX = np.array([400.0, 375.0, 760.0, 795.0])  # a parked forklift, base at y = 795


def _warm(guard: OcclusionGuard, cls: str = "forklift", n: int = 10) -> float:
    for i in range(n):
        assert guard.bottom_edge(1, cls, i / 10, BOX) == 795.0
    return n / 10


def test_hidden_base_is_rebuilt_from_trusted_height() -> None:
    guard = OcclusionGuard()
    t = _warm(guard)
    hidden = np.array([395.0, 378.0, 743.0, 622.0])  # a person covers the wheels
    assert abs(guard.bottom_edge(1, "forklift", t, hidden) - 795.0) < 10
    assert guard.corrected_total == 1
    assert guard.bottom_edge(1, "forklift", t + 0.1, BOX) == 795.0  # visible again


def test_forklift_driving_away_is_not_corrected() -> None:
    guard = OcclusionGuard()
    t = _warm(guard)
    for i in range(1, 15):  # shrinks in both directions: real motion
        k = 1 - 0.03 * i
        w, h = 360 * k, 420 * k
        box = np.array([580 - w / 2, 375.0, 580 + w / 2, 375.0 + h])
        assert guard.bottom_edge(1, "forklift", t + i / 10, box) == box[3]


def test_people_are_left_alone_and_long_changes_are_believed() -> None:
    guard = OcclusionGuard(OcclusionConfig(max_hold_s=1.0))
    short = np.array([400.0, 375.0, 760.0, 600.0])
    _warm(guard, cls="person")
    assert guard.bottom_edge(1, "person", 1.0, short) == 600.0
    guard = OcclusionGuard(OcclusionConfig(max_hold_s=1.0))
    t = _warm(guard)
    out = [guard.bottom_edge(1, "forklift", t + i / 10, short) for i in range(20)]
    assert out[0] == 795.0 and out[-1] == 600.0


def test_forget_drops_state() -> None:
    guard = OcclusionGuard()
    _warm(guard)
    guard.forget([])
    assert guard.bottom_edge(1, "forklift", 2.0, np.array([400.0, 375, 760, 600])) == 600.0
