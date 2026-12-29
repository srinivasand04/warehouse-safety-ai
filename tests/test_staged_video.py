"""The staged near miss: the forklift moves as planned and the hole it leaves is filled."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from core.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import make_staged_video as staged  # noqa: E402


def test_forklift_speeds_up_drives_and_brakes() -> None:
    d = [staged.travelled(t / 30) for t in range(0, 270)]
    steps = np.diff(d) * 30
    assert d[0] == 0 and (steps >= -1e-9).all()
    assert steps.max() == pytest.approx(staged.SPEED, abs=0.01)
    assert steps[-1] == 0  # it stands still at the end
    stop = staged.BRAKE_AT_S + staged.SPEED / staged.BRAKE
    assert staged.travelled(stop + 0.1) == pytest.approx(staged.travelled(stop))


def test_cut_out_leaves_windows_and_a_clean_floor() -> None:
    hall = np.full((staged.H, staged.W, 3), 120, np.uint8)
    x1, y1, x2, y2 = staged.TRUCK
    hall[660:700, 420:480] = (0, 220, 255)  # yellow body
    clean, alpha = staged.cut_out_truck(hall)
    assert alpha.shape == (y2 - y1, x2 - x1)
    assert alpha[680 - y1, 450 - x1] == pytest.approx(1)  # body
    assert alpha[450 - y1, 460 - x1] == pytest.approx(0)  # seen through the cabin
    assert abs(clean[680, 450].astype(int) - 120).max() <= 3
    assert (clean[:300] == 120).all()  # nothing else is touched
