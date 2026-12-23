"""Occlusion guard: keep the foot point honest when something hides an object's base.

The floor position comes from the bottom edge of the box. When a person walks in front of a
parked forklift, the detector's box ends at the person instead of at the wheels: the bottom
edge jumps up and the forklift seems to drive away at 1-2 m/s (seen on Camera_0025, where it
caused false CRITICAL alerts for a forklift that never moves).

A rigid object that really drives away gets smaller in *both* directions. An occluded one
loses height only: its top edge stays and its height / width ratio drops. In that case the
bottom edge is rebuilt from the trusted height of the last seconds.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class OcclusionConfig:
    classes: tuple[str, ...] = ("forklift",)  # rigid objects only; people bend and swing arms
    memory_s: float = 3.0  # how long unoccluded boxes are remembered
    min_samples: int = 5  # boxes needed before the guard acts
    shrink: float = 0.07  # height and height/width must both drop by more than this fraction
    top_tolerance: float = 0.06  # top edge moved less than this fraction of the height
    max_hold_s: float = 5.0  # give up after this long: believe the new box


@dataclass
class _History:
    trusted: deque[tuple[float, float, float, float]] = field(default_factory=deque)
    occluded_since: float | None = None


class OcclusionGuard:
    def __init__(self, config: OcclusionConfig | None = None) -> None:
        self.cfg = config or OcclusionConfig()
        self._tracks: dict[int, _History] = {}
        self.corrected_total = 0

    def bottom_edge(self, track_id: int, cls: str, t: float, xyxy: np.ndarray) -> float:
        """The y pixel of the object's base: the box bottom, or a rebuilt one if hidden."""
        cfg = self.cfg
        x1, y1, x2, y2 = (float(c) for c in xyxy)
        if cls not in cfg.classes or x2 <= x1 or y2 <= y1:
            return y2
        h, ratio = y2 - y1, (y2 - y1) / (x2 - x1)
        hist = self._tracks.setdefault(track_id, _History())
        # While occluded nothing new is trusted, so the memory must not expire meanwhile.
        while (
            hist.occluded_since is None and hist.trusted and t - hist.trusted[0][0] > cfg.memory_s
        ):
            hist.trusted.popleft()
        if len(hist.trusted) >= cfg.min_samples:
            ref_top, ref_h, ref_ratio = np.median([s[1:] for s in hist.trusted], axis=0)
            hidden = (
                h < (1 - cfg.shrink) * ref_h
                and ratio < (1 - cfg.shrink) * ref_ratio
                and abs(y1 - ref_top) < cfg.top_tolerance * ref_h
            )
            if hidden:
                if hist.occluded_since is None:
                    hist.occluded_since = t
                if t - hist.occluded_since <= cfg.max_hold_s:
                    self.corrected_total += 1
                    return y1 + float(ref_h)
                hist.trusted.clear()  # not an occlusion after all: start over
        hist.occluded_since = None
        hist.trusted.append((t, y1, h, ratio))
        return y2

    def forget(self, active_ids: Iterable[int]) -> None:
        keep = set(active_ids)
        self._tracks = {k: v for k, v in self._tracks.items() if k in keep}
