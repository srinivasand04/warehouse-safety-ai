"""Constant velocity: the baseline any learned forecaster has to beat."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def constant_velocity(
    obs: NDArray[np.floating], pred_steps: int, fit_steps: int = 2
) -> NDArray[np.floating]:
    """obs (..., T, 2) -> (..., pred_steps, 2): keep walking at the recent mean velocity.

    fit_steps: velocity = mean over this many last steps (more = smoother, slower to react).
    """
    k = min(max(1, fit_steps), obs.shape[-2] - 1)
    v = (obs[..., -1, :] - obs[..., -1 - k, :]) / k
    steps = np.arange(1, pred_steps + 1, dtype=obs.dtype)[:, None]
    return obs[..., -1:, :] + v[..., None, :] * steps
