"""Danger zones: floor polygons (meters) with rules about who may be inside.

Point-in-polygon uses ray casting: cast a ray to the right of the point and count edge
crossings; an odd count means inside. Works for any simple (non self-intersecting) polygon.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class Zone:
    name: str
    polygon_m: NDArray[np.float64]  # (N, 2) vertices (x, y) in floor meters
    forbidden: frozenset[str]  # classes that must not be inside, e.g. {"person"}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Zone:
        poly = np.asarray(d["polygon"], dtype=float)
        if poly.ndim != 2 or poly.shape[0] < 3 or poly.shape[1] != 2:
            raise ValueError(f"zone {d.get('name')!r}: polygon needs >= 3 [x, y] points")
        forbidden = frozenset(c.lower() for c in d.get("forbidden", ["person"]))
        return cls(name=str(d["name"]), polygon_m=poly, forbidden=forbidden)

    def contains(self, xy: ArrayLike) -> NDArray[np.bool_]:
        return points_in_polygon(xy, self.polygon_m)


def load_zones(items: Iterable[dict[str, Any]] | None) -> list[Zone]:
    return [Zone.from_dict(d) for d in (items or [])]


def points_in_polygon(xy: ArrayLike, polygon: ArrayLike) -> NDArray[np.bool_]:
    p = np.asarray(xy, dtype=float).reshape(-1, 2)
    poly = np.asarray(polygon, dtype=float)
    x, y = p[:, 0:1], p[:, 1:2]  # (N, 1) to broadcast over edges
    x1, y1 = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    straddles = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    crossings = straddles & (x < x_cross)
    return (crossings.sum(axis=1) % 2) == 1
