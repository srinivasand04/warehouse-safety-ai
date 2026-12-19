"""Per-track floor kinematics with a constant-velocity Kalman filter.

Why a Kalman filter: measured floor positions are noisy, and the noise is NOT uniform.
A 4-pixel wobble of a box bottom is ~2 cm right under the camera but ~40 cm at 20 m.
The filter keeps a state [x, y, vx, vy] plus its uncertainty, and blends each new
measurement in proportion to how trustworthy it is:

    predict:  x' = F x            (move by current velocity)
    update:   x  = x' + K (z - H x')   with gain K large when the measurement is precise

Measurement noise R comes from the homography Jacobian at the foot point (pixel noise ->
meters), so far-away detections are automatically smoothed more.

Outliers (occluded legs, ID swaps) are rejected with a Mahalanobis gate: the innovation
z - Hx' is compared with its expected covariance S; d^2 > chi2(99%, 2 dof) = 9.21 means
"this measurement is not plausible for this track".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

CHI2_99_2DOF = 9.21
H_MEAS = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


@dataclass(frozen=True, slots=True)
class KinematicState:
    x: float  # filtered floor position (m)
    y: float
    vx: float  # velocity (m/s)
    vy: float
    speed: float  # |v| (m/s)
    heading_deg: float  # direction of motion, atan2(vy, vx) in [-180, 180]; nan if ~stationary


@dataclass
class _Track:
    x: np.ndarray  # state [x, y, vx, vy]
    p: np.ndarray  # 4x4 covariance
    t: float
    n_updates: int = 1
    rejections: int = 0
    state: KinematicState = field(default=None)  # type: ignore[assignment]


class KinematicsEstimator:
    def __init__(
        self,
        accel_std: float = 1.0,
        default_meas_std_m: float = 0.15,
        init_vel_std: float = 2.0,
        stationary_speed: float = 0.15,
        max_speed: float = 6.0,
        max_speed_by_class: dict[str, float] | None = None,
        max_gap_s: float = 1.0,
        gate_chi2: float = CHI2_99_2DOF,
        max_rejections: int = 15,
        min_updates_for_velocity: int = 3,
    ) -> None:
        """
        accel_std: expected random acceleration (m/s^2); higher = follows turns faster, noisier.
        default_meas_std_m: measurement noise when no pixel covariance is supplied.
        init_vel_std: velocity uncertainty of a brand-new track (m/s).
        stationary_speed: below this (m/s) heading is undefined (nan).
        max_speed / max_speed_by_class: physical limits; speeds above are clamped.
        max_gap_s: a track unseen for longer than this is re-initialised.
        gate_chi2: Mahalanobis gate for outlier rejection.
        max_rejections: after this many rejected measurements in a row, re-initialise
            at the new position (the object really is there).
        min_updates_for_velocity: report zero velocity until the filter has this many updates.
        """
        self.accel_std = accel_std
        self.default_meas_std_m = default_meas_std_m
        self.init_vel_std = init_vel_std
        self.stationary_speed = stationary_speed
        self.max_speed = max_speed
        self.max_speed_by_class = {k.lower(): v for k, v in (max_speed_by_class or {}).items()}
        self.max_gap_s = max_gap_s
        self.gate_chi2 = gate_chi2
        self.max_rejections = max_rejections
        self.min_updates_for_velocity = min_updates_for_velocity
        self._tracks: dict[int, _Track] = {}
        self.rejected_total = 0

    # ------------------------------------------------------------------ public

    def update(
        self,
        track_id: int,
        t: float,
        x: float,
        y: float,
        meas_cov: np.ndarray | None = None,
        cls: str | None = None,
    ) -> KinematicState:
        """Feed one floor measurement (meters) at time t; returns the filtered state."""
        z = np.array([x, y], dtype=float)
        r = meas_cov if meas_cov is not None else np.eye(2) * self.default_meas_std_m**2
        vmax = self.max_speed_by_class.get((cls or "").lower(), self.max_speed)

        trk = self._tracks.get(track_id)
        if trk is None or t - trk.t > self.max_gap_s:
            return self._init(track_id, t, z, r, vmax)

        x_pred, p_pred = self._predict(trk, t - trk.t)
        innov = z - H_MEAS @ x_pred
        s = H_MEAS @ p_pred @ H_MEAS.T + r
        d2 = float(innov @ np.linalg.solve(s, innov))
        if d2 > self.gate_chi2 and trk.n_updates >= self.min_updates_for_velocity:
            trk.rejections += 1
            self.rejected_total += 1
            if trk.rejections <= self.max_rejections:
                return trk.state
            return self._init(track_id, t, z, r, vmax)

        k = p_pred @ H_MEAS.T @ np.linalg.inv(s)
        trk.x = x_pred + k @ innov
        trk.p = (np.eye(4) - k @ H_MEAS) @ p_pred
        trk.t = t
        trk.n_updates += 1
        trk.rejections = 0
        self._clamp(trk, vmax)
        trk.state = self._to_state(trk)
        return trk.state

    def forget(self, active_ids: set[int]) -> None:
        """Drop tracks that are no longer active (bounded memory)."""
        for tid in list(self._tracks):
            if tid not in active_ids:
                del self._tracks[tid]

    # ------------------------------------------------------------------ internals

    def _init(
        self, tid: int, t: float, z: np.ndarray, r: np.ndarray, vmax: float
    ) -> KinematicState:
        p = np.zeros((4, 4))
        p[:2, :2] = r
        p[2:, 2:] = np.eye(2) * self.init_vel_std**2
        trk = _Track(x=np.array([z[0], z[1], 0.0, 0.0]), p=p, t=t)
        trk.state = self._to_state(trk)
        self._tracks[tid] = trk
        return trk.state

    def _predict(self, trk: _Track, dt: float) -> tuple[np.ndarray, np.ndarray]:
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        # Discrete white-noise acceleration model.
        q1 = np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]]) * self.accel_std**2
        q = np.zeros((4, 4))
        q[np.ix_([0, 2], [0, 2])] = q1
        q[np.ix_([1, 3], [1, 3])] = q1
        return f @ trk.x, f @ trk.p @ f.T + q

    @staticmethod
    def _clamp(trk: _Track, vmax: float) -> None:
        speed = math.hypot(trk.x[2], trk.x[3])
        if speed > vmax:
            trk.x[2:] *= vmax / speed

    def _to_state(self, trk: _Track) -> KinematicState:
        x, y, vx, vy = (float(v) for v in trk.x)
        if trk.n_updates < self.min_updates_for_velocity:
            vx = vy = 0.0
        speed = math.hypot(vx, vy)
        heading = math.degrees(math.atan2(vy, vx)) if speed >= self.stationary_speed else math.nan
        return KinematicState(x, y, vx, vy, speed, heading)
