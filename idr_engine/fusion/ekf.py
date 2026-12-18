"""Planar vehicle EKF for GNSS + INS fusion and dead reckoning.

State x = [E, N, psi, v, b_g, b_a]
    E, N  : position in local East/North metres
    psi   : heading, ENU convention (0 = East, counter-clockwise, radians)
    v     : forward speed (m/s, >= 0)
    b_g   : yaw-rate gyro bias (rad/s)
    b_a   : forward accelerometer bias (m/s^2)

Inputs per IMU step (vehicle frame, after alignment):
    omega : yaw rate about the vertical axis (rad/s, CCW positive)
    a_fwd : forward specific force with gravity removed (m/s^2)

Measurement updates (all optional, each a small scalar or 2-D update so the
filter ports one-to-one to Dart for the mobile app):
    GNSS position / speed / course (only on *new* fixes)
    AI speed pseudo-measurement (variance supplied by the network)
    ZUPT (v = 0) and ZARU (omega - b_g = 0) while stationary
    NHC centripetal constraint: a vehicle cannot slide sideways, so the
        measured lateral acceleration must equal v * (omega - b_g)
    Map constraint: road-snapped position and road bearing

Every update uses chi-square innovation gating so jammed or jumping GNSS
fixes and outlier pseudo-measurements are rejected instead of corrupting
the state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from idr_engine.geo import wrap_pi

N_STATES = 6
IE, IN, IPSI, IV, IBG, IBA = range(N_STATES)

# chi-square 99.9 % thresholds for 1 and 2 degrees of freedom
CHI2_1 = 10.83
CHI2_2 = 13.82


@dataclass
class EKFParams:
    """Process and measurement noise. Units are SI; values tuned on IO-VNBD train trips."""

    gyro_noise: float = 0.03          # rad/s/sqrt(Hz): phone gyro + online-calibration error
    accel_noise: float = 0.35         # m/s^2/sqrt(Hz) on forward acceleration
    gyro_bias_rw: float = 2.0e-4      # rad/s/sqrt(s)
    accel_bias_rw: float = 5.0e-3     # m/s^2/sqrt(s)
    pos_noise: float = 0.05           # m/sqrt(s) unmodelled lateral slip
    gnss_pos_min_std: float = 2.5     # m, floor on reported GNSS accuracy
    gnss_speed_std: float = 0.4       # m/s
    gnss_course_std_deg: float = 3.0  # deg at 10 m/s, scaled by 10/v
    zupt_std: float = 0.03            # m/s
    zaru_std: float = 0.003           # rad/s
    nhc_std: float = 0.6              # m/s^2 lateral-acceleration residual
    gate: bool = True
    max_gyro_bias: float = 0.05       # rad/s, residual after calibration (physical limit)
    max_consecutive_rejects: int = 2  # a trusted sensor (GNSS) that keeps disagreeing means *we* drifted
    init_heading_std_deg: float = 20.0
    init_speed_std: float = 2.0
    init_gyro_bias_std: float = 0.01
    init_accel_bias_std: float = 0.2


@dataclass
class EKF:
    params: EKFParams = field(default_factory=EKFParams)
    x: np.ndarray = field(default_factory=lambda: np.zeros(N_STATES))
    P: np.ndarray = field(default_factory=lambda: np.eye(N_STATES))
    initialised: bool = False
    rejected: int = 0
    consecutive_rejects: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ init
    def initialise(self, east: float, north: float, heading: float, speed: float,
                   pos_std: float = 5.0, gyro_bias: float = 0.0) -> None:
        p = self.params
        self.x = np.array([east, north, heading, max(0.0, speed), gyro_bias, 0.0], dtype=float)
        self.P = np.diag([
            pos_std ** 2, pos_std ** 2,
            math.radians(p.init_heading_std_deg) ** 2,
            p.init_speed_std ** 2,
            p.init_gyro_bias_std ** 2,
            p.init_accel_bias_std ** 2,
        ])
        self.initialised = True

    # --------------------------------------------------------------- predict
    def freeze_gyro_bias(self) -> None:
        """Hold b_g at 0 with no uncertainty (used until the yaw axis is calibrated)."""
        self.x[IBG] = 0.0
        self.P[IBG, :] = 0.0
        self.P[:, IBG] = 0.0
        self.P[IBG, IBG] = 1e-8

    def predict(self, omega: float, a_fwd: float, dt: float, q_scale: float = 1.0,
                heading_q_scale: float = 1.0) -> None:
        if dt <= 0.0:
            return
        p = self.params
        E, N, psi, v, bg, ba = self.x
        w = omega - bg
        a = a_fwd - ba
        psi_mid = psi + 0.5 * w * dt
        c, s = math.cos(psi_mid), math.sin(psi_mid)

        self.x = np.array([
            E + v * c * dt,
            N + v * s * dt,
            float(wrap_pi(psi + w * dt)),
            max(0.0, v + a * dt),
            bg,
            ba,
        ])

        F = np.eye(N_STATES)
        F[IE, IPSI] = -v * s * dt
        F[IE, IV] = c * dt
        F[IE, IBG] = 0.5 * v * s * dt * dt
        F[IN, IPSI] = v * c * dt
        F[IN, IV] = s * dt
        F[IN, IBG] = -0.5 * v * c * dt * dt
        F[IPSI, IBG] = -dt
        F[IV, IBA] = -dt

        Q = np.diag([
            (p.pos_noise ** 2) * dt,
            (p.pos_noise ** 2) * dt,
            (p.gyro_noise ** 2) * dt * heading_q_scale,
            (p.accel_noise ** 2) * dt * q_scale,
            (p.gyro_bias_rw ** 2) * dt,
            (p.accel_bias_rw ** 2) * dt,
        ])
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    # --------------------------------------------------------------- updates
    def _update(self, y: np.ndarray, H: np.ndarray, R: np.ndarray, chi2: float, key: str = "",
                only: tuple[int, ...] | None = None) -> bool:
        S = H @ self.P @ H.T + R
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False
        if self.params.gate and chi2 > 0:
            d2 = float(y @ S_inv @ y)
            n_rej = self.consecutive_rejects.get(key, 0)
            if d2 > chi2 and (not key or n_rej < self.params.max_consecutive_rejects):
                self.rejected += 1
                self.consecutive_rejects[key] = n_rej + 1
                return False
            if d2 > chi2:
                # Diverged: the trusted sensor has disagreed repeatedly. Re-open the
                # covariance along the measured states so this update fully re-anchors
                # the filter instead of nudging it (filter reset / re-initialisation).
                self.P = self.P + H.T @ np.diag(y ** 2) @ H
                self.resets = getattr(self, "resets", 0) + 1
                S = H @ self.P @ H.T + R
                S_inv = np.linalg.inv(S)
        if key:
            self.consecutive_rejects[key] = 0
        K = self.P @ H.T @ S_inv
        if only is not None:          # constraint allowed to correct only some states
            mask = np.zeros(N_STATES)
            mask[list(only)] = 1.0
            K = K * mask[:, None]
        self.x = self.x + K @ y
        self.x[IPSI] = float(wrap_pi(self.x[IPSI]))
        self.x[IV] = max(0.0, self.x[IV])
        self.x[IBG] = float(np.clip(self.x[IBG], -self.params.max_gyro_bias, self.params.max_gyro_bias))
        I_KH = np.eye(N_STATES) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T   # Joseph form (valid for any gain)
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def update_position(self, east: float, north: float, std: float, gate: bool = True) -> bool:
        std = max(std, self.params.gnss_pos_min_std)
        H = np.zeros((2, N_STATES))
        H[0, IE] = 1.0
        H[1, IN] = 1.0
        y = np.array([east - self.x[IE], north - self.x[IN]])
        return self._update(y, H, np.eye(2) * std ** 2, CHI2_2 if gate else 0.0, key="gnss_pos")

    def update_speed(self, speed: float, std: float, gate: bool = True, key: str = "") -> bool:
        H = np.zeros((1, N_STATES))
        H[0, IV] = 1.0
        y = np.array([speed - self.x[IV]])
        return self._update(y, H, np.array([[std ** 2]]), CHI2_1 if gate else 0.0, key=key)

    def update_heading(self, heading: float, std: float, gate: bool = True, key: str = "") -> bool:
        H = np.zeros((1, N_STATES))
        H[0, IPSI] = 1.0
        y = np.array([float(wrap_pi(heading - self.x[IPSI]))])
        return self._update(y, H, np.array([[std ** 2]]), CHI2_1 if gate else 0.0, key=key)

    def update_gnss_course(self, course_enu: float, speed: float) -> bool:
        """GNSS course is only meaningful while moving; its noise shrinks with speed."""
        if speed < 3.0:
            return False
        std = math.radians(self.params.gnss_course_std_deg) * 10.0 / max(speed, 3.0)
        return self.update_heading(course_enu, std, key="gnss_course")

    def update_zupt(self) -> bool:
        return self.update_speed(0.0, self.params.zupt_std, gate=False)

    def update_zaru(self, omega: float) -> bool:
        """While stationary the true yaw rate is zero, so the gyro reading is pure bias."""
        H = np.zeros((1, N_STATES))
        H[0, IBG] = 1.0
        y = np.array([omega - self.x[IBG]])
        return self._update(y, H, np.array([[self.params.zaru_std ** 2]]), 0.0)

    def update_nhc(self, a_lat: float, omega: float, std: float | None = None) -> bool:
        """Non-holonomic constraint: no sideways slip => a_lat = v * (omega - b_g).

        This ties speed to the turn rate, so every corner during an outage
        becomes a speed observation instead of letting speed drift freely.
        """
        v, bg = self.x[IV], self.x[IBG]
        w = omega - bg
        if abs(w) < 0.03:            # nearly straight: no information on v
            return False
        H = np.zeros((1, N_STATES))
        H[0, IV] = w
        H[0, IBG] = -v
        y = np.array([a_lat - v * w])
        r = (std if std is not None else self.params.nhc_std) ** 2
        return self._update(y, H, np.array([[r]]), CHI2_1)

    # ------------------------------------------------------------- accessors
    @property
    def pos_std(self) -> float:
        return float(math.sqrt(max(0.0, 0.5 * (self.P[IE, IE] + self.P[IN, IN]))))

    def snapshot(self) -> dict:
        return {
            "east": float(self.x[IE]),
            "north": float(self.x[IN]),
            "heading": float(self.x[IPSI]),
            "speed": float(self.x[IV]),
            "gyro_bias": float(self.x[IBG]),
            "accel_bias": float(self.x[IBA]),
            "pos_std": self.pos_std,
        }
