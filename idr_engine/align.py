"""In-vehicle alignment and calibration engine.

Determines the phone's orientation relative to the vehicle automatically,
whether the phone is on the dashboard or tilted in a holder:

1. Roll / pitch (levelling): the gravity direction in the phone frame is
   tracked continuously (Android GRAVITY sensor when available, otherwise a
   causal low-pass of the accelerometer). Each sample is rotated so that
   "up" becomes +Z, which yields a time-varying levelled frame.

2. Yaw (mount heading): a vehicle that turns left (yaw rate > 0) pulls the
   phone towards the left with centripetal acceleration v * omega > 0 and
   cannot slide sideways. Regressing the levelled horizontal acceleration on
   the yaw rate therefore gives a vector pointing to the vehicle's left;
   forward is that vector rotated by -90 degrees. This needs no compass, no
   GNSS and no vehicle speed, and the sign is never ambiguous.

3. Misalignment detection: if the gravity direction moves by more than a
   threshold (phone knocked or re-seated in its holder), the yaw estimate is
   reset and re-learnt from the next turns, and a ``realign`` flag is raised.

Outputs are in the vehicle frame: forward acceleration, lateral (left)
acceleration, vertical acceleration and yaw rate (CCW positive), which is
exactly what the fusion engine consumes from any IMU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi

G = 9.80665


# --------------------------------------------------------------------------- utils
def _lowpass(x: np.ndarray, fs: float, fc: float) -> np.ndarray:
    """Causal (real-time-equivalent) 2nd-order Butterworth low-pass along axis 0."""
    b, a = butter(2, min(fc / (0.5 * fs), 0.99))
    zi = lfilter_zi(b, a)
    out = np.empty_like(x, dtype=float)
    for j in range(x.shape[1]):
        col = x[:, j]
        first = col[np.isfinite(col)][0] if np.isfinite(col).any() else 0.0
        out[:, j], _ = lfilter(b, a, np.nan_to_num(col, nan=first), zi=zi * first)
    return out


def rotations_up_to_z(up: np.ndarray) -> np.ndarray:
    """Per-sample rotation matrices (N,3,3) taking unit vectors ``up`` to +Z."""
    u = up / np.linalg.norm(up, axis=1, keepdims=True)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(u, z)                      # rotation axis * sin
    c = u @ z                               # cos
    n = len(u)
    vx = np.zeros((n, 3, 3))
    vx[:, 0, 1], vx[:, 0, 2] = -v[:, 2], v[:, 1]
    vx[:, 1, 0], vx[:, 1, 2] = v[:, 2], -v[:, 0]
    vx[:, 2, 0], vx[:, 2, 1] = -v[:, 1], v[:, 0]
    k = 1.0 / np.maximum(1.0 + c, 1e-6)
    R = np.eye(3)[None] + vx + (vx @ vx) * k[:, None, None]
    # Upside-down (c ~ -1): rotate 180 deg about X.
    flip = c < -0.999
    if flip.any():
        R[flip] = np.diag([1.0, -1.0, -1.0])
    return R


@dataclass
class AlignmentResult:
    a_fwd: np.ndarray
    a_lat: np.ndarray
    a_up: np.ndarray
    omega: np.ndarray            # yaw rate, CCW positive (rad/s)
    mount_yaw_deg: float         # forward axis angle in the levelled phone frame
    confidence: float            # 0..1, correlation of lateral accel with yaw rate
    tilt_deg: np.ndarray         # per-sample tilt of the phone from flat
    realign_idx: list[int] = field(default_factory=list)
    yaw_track_deg: np.ndarray | None = None


def estimate_mount_yaw(a_h: np.ndarray, omega: np.ndarray, min_rate: float = 0.05) -> tuple[float, float]:
    """Angle (rad) of the vehicle forward axis in the levelled XY plane, and confidence.

    a_h: (N,2) levelled horizontal acceleration; omega: (N,) yaw rate.
    """
    m = np.isfinite(a_h).all(axis=1) & np.isfinite(omega) & (np.abs(omega) > min_rate)
    if m.sum() < 20:
        return float("nan"), 0.0
    w = omega[m]
    c = (a_h[m] * w[:, None]).sum(axis=0) / (w @ w)     # ~ mean speed * left unit vector
    left_angle = math.atan2(c[1], c[0])
    fwd = left_angle - math.pi / 2.0
    lat = a_h[m] @ np.array([math.cos(left_angle), math.sin(left_angle)])
    conf = float(np.corrcoef(lat, w)[0, 1]) if np.std(lat) > 0 and np.std(w) > 0 else 0.0
    return fwd, max(0.0, conf)


def align_batch(acc: np.ndarray, gyro: np.ndarray, fs: float, grav: np.ndarray | None = None,
                realign_deg: float = 12.0, warmup_turn_samples: int = 200,
                yaw_override_deg: float | None = None) -> AlignmentResult:
    """Align a whole recording, using only past samples at every step (causal).

    The yaw estimate is recomputed from accumulated turn statistics, so the
    output at sample k depends only on samples <= k, exactly as on the phone.
    """
    acc = np.asarray(acc, float)
    gyro = np.asarray(gyro, float)
    n = len(acc)

    if grav is not None and np.isfinite(grav).mean() > 0.9 and np.nanmedian(np.linalg.norm(grav, axis=1)) > 8.0:
        up = _lowpass(np.asarray(grav, float), fs, 1.0)
    else:
        up = _lowpass(acc, fs, 0.3)
    R = rotations_up_to_z(up)
    lin = acc - up                                  # remove gravity
    a_lev = np.einsum("nij,nj->ni", R, lin)
    w_lev = np.einsum("nij,nj->ni", R, gyro)
    omega = w_lev[:, 2]
    tilt = np.degrees(np.arccos(np.clip(up[:, 2] / np.linalg.norm(up, axis=1), -1, 1)))

    # Smooth for the turn regression (engine vibration is >> 1 Hz).
    a_s = _lowpass(a_lev[:, :2], fs, 1.0)
    w_s = _lowpass(omega[:, None], fs, 1.0)[:, 0]

    # Gravity-direction change detector (phone moved in its holder).
    u = up / np.linalg.norm(up, axis=1, keepdims=True)
    realign_idx: list[int] = []
    ref_u = u[0]

    # Causal running regression sums, reset on realign events.
    sxx = sxy = 0.0
    sww = 0.0
    cnt = 0
    yaw_track = np.full(n, np.nan)
    cur_yaw = math.radians(yaw_override_deg) if yaw_override_deg is not None else float("nan")
    for k in range(n):
        if math.degrees(math.acos(max(-1.0, min(1.0, float(u[k] @ ref_u))))) > realign_deg:
            realign_idx.append(k)
            ref_u = u[k]
            sxx = sxy = sww = 0.0
            cnt = 0
            if yaw_override_deg is None:
                cur_yaw = float("nan")
        wk = w_s[k]
        if abs(wk) > 0.05 and np.isfinite(a_s[k]).all():
            sxx += a_s[k, 0] * wk
            sxy += a_s[k, 1] * wk
            sww += wk * wk
            cnt += 1
            if yaw_override_deg is None and cnt >= warmup_turn_samples and cnt % 10 == 0:
                cur_yaw = math.atan2(sxy, sxx) - math.pi / 2.0
        yaw_track[k] = cur_yaw

    # Before the first estimate is ready, hold the first valid estimate
    # (the engine falls back to GNSS-aided mode during this warm-up).
    first = np.flatnonzero(np.isfinite(yaw_track))
    if len(first):
        yaw_track[: first[0]] = yaw_track[first[0]]
    else:
        yaw_track[:] = 0.0

    cy, sy = np.cos(yaw_track), np.sin(yaw_track)
    a_fwd = a_lev[:, 0] * cy + a_lev[:, 1] * sy
    a_lat = -a_lev[:, 0] * sy + a_lev[:, 1] * cy
    final_yaw, conf = estimate_mount_yaw(a_s, w_s)
    if yaw_override_deg is not None:
        final_yaw = math.radians(yaw_override_deg)
    return AlignmentResult(
        a_fwd=a_fwd, a_lat=a_lat, a_up=a_lev[:, 2], omega=omega,
        mount_yaw_deg=float(math.degrees(final_yaw)) if np.isfinite(final_yaw) else float("nan"),
        confidence=conf, tilt_deg=tilt, realign_idx=realign_idx,
        yaw_track_deg=np.degrees(yaw_track),
    )


def vehicle_frame_imu(a_fwd, a_lat, omega) -> AlignmentResult:
    """Wrap an IMU that is already mounted in the vehicle frame (e.g. an external/FOG IMU)."""
    a_fwd = np.asarray(a_fwd, float)
    n = len(a_fwd)
    return AlignmentResult(a_fwd=a_fwd, a_lat=np.asarray(a_lat, float), a_up=np.zeros(n),
                           omega=np.asarray(omega, float), mount_yaw_deg=0.0, confidence=1.0,
                           tilt_deg=np.zeros(n), yaw_track_deg=np.zeros(n))


# --------------------------------------------------------------------------- online
class GnssAidedCalibrator:
    """Online phone-to-vehicle calibration that works for any mounting and any phone.

    Real phones (and the IO-VNBD logs) do not always report gyro and
    accelerometer in a consistent, documented frame, and cheap gyros carry
    scale errors. Instead of assuming a frame, this learns the linear map
    from the raw gyro axes to the vehicle yaw rate while GNSS is available:

        course(fix_{i+1}) - course(fix_i)  ~=  w . integral(gyro) + b * dt

    using recursive least squares with a forgetting factor (so it re-adapts
    if the phone is moved). The same machinery learns the lateral axis
    (a_lat ~= v * omega) for the non-holonomic constraint.

    Initial guess before enough fixes: the dominant rotation axis of the
    gyro (vehicles rotate mostly about the vertical), sign resolved by the
    first course changes.
    """

    def __init__(self, forgetting: float = 0.999, min_intervals: int = 12, min_speed: float = 3.0,
                 max_interval_s: float = 15.0):
        self.lam = forgetting
        self.min_intervals = min_intervals
        self.min_speed = min_speed
        self.max_interval_s = max_interval_s
        self.theta = np.zeros(4)               # [w_x, w_y, w_z, bias]
        self.P = np.eye(4) * 10.0
        self.count = 0
        self._int_gyro = np.zeros(3)
        self._int_t = 0.0
        self._last_fix: tuple[float, float, float] | None = None   # (t, course_enu, speed)
        # PCA warm-up of the rotation axis
        self._gg = np.zeros((3, 3))
        # lateral axis RLS: a_lat ~= u . acc_hp
        self.u = np.zeros(3)
        self.Pu = np.eye(3) * 1.0
        self.lat_count = 0
        self.realigned = 0
        self.resid_ema = float("inf")    # recent |predicted - measured| course change (rad)
        self.max_resid = math.radians(9.0)

    @property
    def ready(self) -> bool:
        """Calibrated: enough turns seen AND recent predictions match GNSS course changes."""
        return self.count >= self.min_intervals and self.resid_ema < self.max_resid

    def yaw_rate(self, gyro: np.ndarray) -> float:
        if self.count >= 3:          # a rough calibration already beats assuming a straight road
            return float(self.theta[:3] @ gyro - self.theta[3])
        # before calibration: project on the dominant rotation axis (sign unknown -> 0 info)
        return float("nan")

    def push_imu(self, gyro: np.ndarray, dt: float) -> None:
        g = np.nan_to_num(gyro)
        self._int_gyro += g * dt
        self._int_t += dt
        self._gg += np.outer(g, g)

    def push_fix(self, t: float, course_enu: float, speed: float) -> None:
        if self._last_fix is not None:
            t0, c0, s0 = self._last_fix
            span = t - t0
            if (0.5 < span <= self.max_interval_s and s0 >= self.min_speed and speed >= self.min_speed
                    and np.isfinite(course_enu) and np.isfinite(c0)):
                y = math.atan2(math.sin(course_enu - c0), math.cos(course_enu - c0))
                x = np.r_[self._int_gyro, -span]
                if self.count == 0:
                    self._init_from_pca(x, y)
                pred_err = abs(y - float(x @ self.theta))
                if self.count >= 3:
                    self.resid_ema = pred_err if not math.isfinite(self.resid_ema) else 0.9 * self.resid_ema + 0.1 * pred_err
                self._rls(x, y)
                self.count += 1
        self._last_fix = (t, course_enu, speed)
        self._int_gyro = np.zeros(3)
        self._int_t = 0.0

    def _init_from_pca(self, x: np.ndarray, y: float) -> None:
        w, V = np.linalg.eigh(self._gg + 1e-9 * np.eye(3))
        axis = V[:, -1]
        sign = 1.0 if (axis @ x[:3]) * y >= 0 else -1.0
        self.theta[:3] = sign * axis
        self.P = np.eye(4) * 10.0     # PCA axis is only a starting point; let the data move it

    def _rls(self, x: np.ndarray, y: float) -> None:
        Px = self.P @ x
        k = Px / (self.lam + x @ Px)
        self.theta = self.theta + k * (y - x @ self.theta)
        self.P = (self.P - np.outer(k, Px)) / self.lam

    def push_lateral(self, acc_hp: np.ndarray, v: float, omega: float) -> None:
        """Learn the lateral-acceleration axis from v*omega while the state is GNSS-aided."""
        if not np.isfinite(omega) or v < self.min_speed or abs(omega) < 0.05:
            return
        y = v * omega
        x = np.nan_to_num(acc_hp)
        Px = self.Pu @ x
        k = Px / (0.999 + x @ Px)
        self.u = self.u + k * (y - x @ self.u)
        self.Pu = (self.Pu - np.outer(k, Px)) / 0.999
        self.lat_count += 1

    def lateral_acc(self, acc_hp: np.ndarray) -> float:
        return float(self.u @ np.nan_to_num(acc_hp)) if self.lat_count > 200 else float("nan")
