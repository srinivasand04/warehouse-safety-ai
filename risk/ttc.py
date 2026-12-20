"""Time-to-collision (TTC) and closest point of approach (CPA) under constant velocity.

Model each object as a disc on the floor. With relative position p = p_b - p_a and
relative velocity v = v_b - v_a, the gap after t seconds is |p + v t|. They "collide"
when that gap drops to R = r_a + r_b:

    |p + v t|^2 = R^2   ->   (v.v) t^2 + 2 (p.v) t + (p.p - R^2) = 0

TTC is the smallest t >= 0 solving it (inf if they never touch, 0 if already touching).
CPA is the moment of minimum gap: t* = -(p.v)/(v.v), clamped to t >= 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Encounter:
    distance_m: float  # current centre distance
    closing_speed: float  # m/s, > 0 when approaching (rate the distance shrinks)
    ttc_s: float  # time until the discs touch; inf if never
    cpa_time_s: float  # time of closest approach (>= 0)
    cpa_distance_m: float  # centre distance at closest approach


def encounter(
    pa: tuple[float, float],
    va: tuple[float, float],
    pb: tuple[float, float],
    vb: tuple[float, float],
    radius_m: float,
) -> Encounter:
    px, py = pb[0] - pa[0], pb[1] - pa[1]
    vx, vy = vb[0] - va[0], vb[1] - va[1]
    dist = math.hypot(px, py)
    pv = px * vx + py * vy
    vv = vx * vx + vy * vy
    closing = -pv / dist if dist > 1e-9 else 0.0

    # No relative motion -> the gap never changes, closest approach is now.
    t_cpa = 0.0 if vv < 1e-12 else max(0.0, -pv / vv)
    cpa = math.hypot(px + vx * t_cpa, py + vy * t_cpa)

    if dist <= radius_m:
        ttc = 0.0
    elif vv < 1e-12 or pv >= 0:  # not approaching
        ttc = math.inf
    else:
        c = dist * dist - radius_m * radius_m
        disc = pv * pv - vv * c
        ttc = math.inf if disc < 0 else (-pv - math.sqrt(disc)) / vv
    return Encounter(dist, closing, ttc, t_cpa, cpa)
