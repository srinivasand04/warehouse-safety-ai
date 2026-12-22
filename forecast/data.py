"""Trajectories for forecasting: scenes, observation/future windows, batching.

A Scene is a dense array: position of every agent at every time step (NaN = not visible).
A window is a slice of it: `obs_steps` in the past (input) + `pred_steps` ahead (target).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

CLASSES = ("person", "forklift")
_FRAME_LINE = re.compile(r'^\s*\{?\s*"(\d+)"\s*:\s*(\[.*\])\s*[,}]*\s*$', re.DOTALL)


@dataclass(frozen=True)
class WindowConfig:
    dt_s: float = 0.2
    obs_steps: int = 10
    pred_steps: int = 15
    stride_steps: int = 3

    def __post_init__(self) -> None:
        if self.dt_s <= 0 or self.obs_steps < 2 or self.pred_steps < 1 or self.stride_steps < 1:
            raise ValueError("need dt_s > 0, obs_steps >= 2, pred_steps >= 1, stride_steps >= 1")

    @property
    def horizon_s(self) -> float:
        return self.dt_s * self.pred_steps


@dataclass(frozen=True)
class Scene:
    xy: NDArray[np.float32]  # (T, N, 2) floor meters, NaN where the agent is absent
    cls: NDArray[np.int64]  # (N,) index into CLASSES
    ids: NDArray[np.int64]  # (N,)
    dt_s: float

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, xy=self.xy, cls=self.cls, ids=self.ids, dt_s=self.dt_s)

    @classmethod
    def load(cls, path: Path) -> Scene:
        with np.load(path) as z:
            return cls(z["xy"], z["cls"], z["ids"], float(z["dt_s"]))


def parse_ground_truth(
    lines: Iterable[str], class_map: Mapping[str, str], fps: float, dt_s: float
) -> Scene:
    """NVIDIA ground_truth.json (one frame per line) -> Scene, without loading the whole file."""
    step = max(1, round(fps * dt_s))
    frames: dict[int, dict[int, tuple[float, float]]] = {}
    classes: dict[int, int] = {}
    n_lines = 0
    for line in lines:
        if line.strip() in ("", "{", "}"):
            continue
        m = _FRAME_LINE.match(line)
        if m is None:
            raise ValueError(f"unexpected ground-truth line: {line[:80]!r}")
        n_lines += 1
        frame = int(m.group(1))
        if frame % step:
            continue
        pos: dict[int, tuple[float, float]] = {}
        for obj in json.loads(m.group(2)):
            target = class_map.get(obj["object type"])
            if target is None:
                continue
            oid = int(obj["object id"])
            classes[oid] = CLASSES.index(target)
            pos[oid] = (obj["3d location"][0], obj["3d location"][1])
        frames[frame // step] = pos
    if not frames or not classes:
        raise ValueError(f"no usable objects in the ground truth ({n_lines} frames read)")
    ids = sorted(classes)
    col = {oid: i for i, oid in enumerate(ids)}
    xy = np.full((max(frames) + 1, len(ids), 2), np.nan, dtype=np.float32)
    for t, pos in frames.items():
        for oid, p in pos.items():
            xy[t, col[oid]] = p
    return Scene(xy, np.array([classes[i] for i in ids]), np.array(ids), step / fps)


def scene_from_tracks(rows: Iterable[Any], dt_s: float, max_gap_s: float = 0.5) -> Scene:
    """Track records (t, track_id, cls, x_m, y_m) -> Scene on a regular time grid."""
    tracks: dict[int, list[tuple[float, float, float]]] = {}
    classes: dict[int, int] = {}
    for r in rows:
        if r.cls not in CLASSES:
            continue
        tracks.setdefault(r.track_id, []).append((r.t, r.x_m, r.y_m))
        classes[r.track_id] = CLASSES.index(r.cls)
    if not tracks:
        raise ValueError("no person/forklift tracks")
    t0 = min(p[0][0] for p in tracks.values())
    t1 = max(p[-1][0] for p in tracks.values())
    grid = t0 + np.arange(int((t1 - t0) / dt_s + 1e-6) + 1) * dt_s
    ids = sorted(tracks)
    xy = np.full((len(grid), len(ids), 2), np.nan, dtype=np.float32)
    for i, tid in enumerate(ids):
        p = np.array(sorted(tracks[tid]))
        inside = (grid >= p[0, 0] - 1e-6) & (grid <= p[-1, 0] + 1e-6)
        nxt = np.clip(np.searchsorted(p[:, 0], grid - 1e-9), 0, len(p) - 1)
        prv = np.clip(nxt - 1, 0, len(p) - 1)
        on_sample = np.abs(p[nxt, 0] - grid) < 1e-6
        inside &= on_sample | (p[nxt, 0] - p[prv, 0] <= max_gap_s)
        xy[inside, i, 0] = np.interp(grid[inside], p[:, 0], p[:, 1])
        xy[inside, i, 1] = np.interp(grid[inside], p[:, 0], p[:, 2])
    return Scene(xy, np.array([classes[i] for i in ids]), np.array(ids), dt_s)


@dataclass(frozen=True)
class Batch:
    """B windows padded to the same number of agents N."""

    obs: NDArray[np.float32]  # (B, N, obs, 2); padded agents are 0
    fut: NDArray[np.float32]  # (B, N, pred, 2)
    cls: NDArray[np.int64]  # (B, N)
    mask: NDArray[np.bool_]  # (B, N) real agent


class Windows:
    """Every window of the scenes. An agent is kept if visible for the whole window."""

    def __init__(self, scenes: Sequence[Scene], cfg: WindowConfig) -> None:
        self.cfg = cfg
        self.items: list[tuple[Scene, int, NDArray[np.intp]]] = []
        length = cfg.obs_steps + cfg.pred_steps
        for s in scenes:
            if abs(s.dt_s - cfg.dt_s) > 1e-6:
                raise ValueError(f"scene dt {s.dt_s} != window dt {cfg.dt_s}: run prepare again")
            ok = np.isfinite(s.xy).all(axis=2)
            for t in range(0, len(s.xy) - length + 1, cfg.stride_steps):
                agents = np.flatnonzero(ok[t : t + length].all(axis=0))
                if len(agents):
                    self.items.append((s, t, agents))

    def __len__(self) -> int:
        return len(self.items)

    def batch(self, idx: Sequence[int]) -> Batch:
        cfg = self.cfg
        items = [self.items[i] for i in idx]
        n = max(len(a) for _, _, a in items)
        b = len(items)
        obs = np.zeros((b, n, cfg.obs_steps, 2), dtype=np.float32)
        fut = np.zeros((b, n, cfg.pred_steps, 2), dtype=np.float32)
        cls = np.zeros((b, n), dtype=np.int64)
        mask = np.zeros((b, n), dtype=bool)
        for k, (s, t, a) in enumerate(items):
            w = s.xy[t : t + cfg.obs_steps + cfg.pred_steps, a].transpose(1, 0, 2)
            obs[k, : len(a)], fut[k, : len(a)] = w[:, : cfg.obs_steps], w[:, cfg.obs_steps :]
            cls[k, : len(a)] = s.cls[a]
            mask[k, : len(a)] = True
        return Batch(obs, fut, cls, mask)
