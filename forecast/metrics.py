"""ADE / FDE: how far the predicted path is from the real one, in meters.

ADE = average displacement error over all predicted steps; FDE = error at the last step (3 s).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from forecast.data import CLASSES, Batch, Windows

MOVING_MPS = 0.3  # mean speed over the window that counts as moving
Predict = Callable[[Batch], NDArray[np.floating]]


def displacement_errors(
    pred: NDArray[np.floating], fut: NDArray[np.floating]
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """(ADE, FDE) per agent for arrays (..., pred_steps, 2)."""
    d = np.linalg.norm(pred - fut, axis=-1)
    return d.mean(axis=-1), d[..., -1]


def evaluate(
    predictors: dict[str, Predict],
    windows: Windows,
    batch_size: int = 16,
    noise_std_m: float = 0.0,
    seed: int = 0,
) -> dict[str, dict[str, dict[str, float]]]:
    """{predictor: {group: {ade, fde, n}}} on identical inputs. Groups: all, moving, per class."""
    rng = np.random.default_rng(seed)
    dt = windows.cfg.dt_s
    errs: dict[str, list[NDArray[np.floating]]] = {k: [] for k in predictors}
    cls_all, moving_all = [], []
    for i in range(0, len(windows), batch_size):
        b = windows.batch(range(i, min(i + batch_size, len(windows))))
        m = b.mask
        path = np.concatenate([b.obs, b.fut], axis=2)
        speed = np.linalg.norm(np.diff(path, axis=2), axis=-1).mean(axis=-1) / dt
        cls_all.append(b.cls[m])
        moving_all.append(speed[m] > MOVING_MPS)
        obs = b.obs
        if noise_std_m > 0:
            obs = obs + rng.normal(0, noise_std_m, obs.shape).astype(np.float32)
        noisy = Batch(obs, b.fut, b.cls, m)
        for name, fn in predictors.items():
            ade, fde = displacement_errors(fn(noisy), b.fut)
            errs[name].append(np.stack([ade[m], fde[m]], axis=1))
    cls, moving = np.concatenate(cls_all), np.concatenate(moving_all)
    groups = {"all": np.ones(len(cls), bool), "moving": moving}
    groups |= {c: cls == i for i, c in enumerate(CLASSES)}
    groups |= {f"moving_{c}": (cls == i) & moving for i, c in enumerate(CLASSES)}
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, e in errs.items():
        e_all = np.concatenate(e)
        out[name] = {
            g: {
                "ade": float(e_all[s, 0].mean()),
                "fde": float(e_all[s, 1].mean()),
                "n": int(s.sum()),
            }
            for g, s in groups.items()
            if s.any()
        }
    return out
