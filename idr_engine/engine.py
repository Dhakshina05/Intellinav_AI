"""Streaming Intelligent Dead Reckoning engine (edge-deployable).

    engine = IDREngine.from_model("models/idrnet")
    for each IMU sample:
        engine.push_imu(t, acc_xyz, gyro_xyz)          # any rate; features run at 10 Hz
    for each GNSS fix (whenever one arrives):
        engine.push_gnss(t, lat, lon, speed, course_deg, accuracy_m, satellites)
    state = engine.state()                              # position, heading, speed, mode, ...

The same engine handles an IMU already mounted in the vehicle frame (an
external or FOG IMU) via ``push_vehicle_imu(t, a_fwd, a_lat, yaw_rate)``.
No files, no Flask, no network: pure numpy (+ optional onnxruntime).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np

from idr_engine.align import GnssAidedCalibrator
from idr_engine.fusion.deficit import DeficitParams, GnssDeficitHandler, NavMode
from idr_engine.fusion.ekf import EKF, EKFParams
from idr_engine.geo import compass_deg_to_enu_rad, enu_rad_to_compass_deg, enu_to_latlon, latlon_to_enu
from idr_engine.ml.features import FeatureStream, N_CH
from idr_engine.ml.idrnet import WINDOW, NumpyIDRNet
from idr_engine.ml.speedtracker import BLOCK, NumpySpeedTracker, block_from_window


@dataclass
class EngineConfig:
    feature_dt: float = 0.1            # model input rate (10 Hz)
    infer_every: int = 5               # run the network every 5 feature samples (2 Hz)
    speed_var_scale: float = 1.0       # calibration of the network variance (tuned on val)
    speed_std_floor: float = 0.3
    stationary_threshold: float = 0.9
    shock_threshold: float = 0.5
    use_ml_speed: bool = True
    use_zupt: bool = True
    use_nhc: bool = True
    use_ml_variance: bool = True       # AI-adaptive measurement noise
    use_tracker: bool = True           # AI outage speed tracker (anchored to last GNSS speed)
    tracker_var_scale: float = 1.0
    map_matcher: object | None = None  # optional online map matcher
    ekf: EKFParams = field(default_factory=EKFParams)
    deficit: DeficitParams = field(default_factory=DeficitParams)


class IDREngine:
    def __init__(self, model=None, config: EngineConfig | None = None, tracker: NumpySpeedTracker | None = None):
        self.cfg = config or EngineConfig()
        self.model = model
        self.tracker = tracker
        self.track_out = (float("nan"), float("nan"))
        self.ekf = EKF(self.cfg.ekf)
        self.deficit = GnssDeficitHandler(self.cfg.deficit)
        self.calib = GnssAidedCalibrator()
        self.features = FeatureStream(self.cfg.feature_dt)
        self.buf: deque = deque(maxlen=WINDOW)
        self.origin: tuple[float, float] | None = None
        self.t: float | None = None
        self.n_feat = 0
        self.ml = {"speed": float("nan"), "std": float("nan"), "p_stationary": 0.0, "p_shock": 0.0, "p_handling": 0.0}
        self._acc_lp: np.ndarray | None = None
        self._display_off = (0.0, 0.0)
        self.last_omega = 0.0
        self._acc_sum = np.zeros(3)
        self._gyr_sum = np.zeros(3)
        self._n_sum = 0
        self._next_tick: float | None = None

    @classmethod
    def from_model(cls, model_dir: str | Path | None, config: EngineConfig | None = None) -> "IDREngine":
        model = tracker = None
        if model_dir is not None:
            p = Path(model_dir) / "idrnet.json"
            if p.is_file():
                model = NumpyIDRNet.load(p)
            q = Path(model_dir) / "speedtracker.json"
            if q.is_file():
                tracker = NumpySpeedTracker.load(q)
        return cls(model, config, tracker)

    # ------------------------------------------------------------------ IMU
    def push_imu(self, t: float, acc, gyro) -> None:
        """Feed one raw IMU sample (phone or any IMU in an unknown frame), at any rate.

        The filter predicts at the sensor rate; the AI features and network run on a
        10 Hz stream (samples averaged over each 0.1 s, which also anti-aliases
        100-200 Hz input) exactly as during training.
        """
        acc = np.nan_to_num(np.asarray(acc, float))
        gyro = np.nan_to_num(np.asarray(gyro, float))
        dt = 0.0 if self.t is None else max(0.0, t - self.t)
        self.t = t
        self.calib.push_imu(gyro, dt)

        omega = self.calib.yaw_rate(gyro)
        calibrated = np.isfinite(omega)
        if not calibrated:
            omega = 0.0
        self.last_omega = omega

        if self.ekf.initialised:
            trusted = self.calib.ready
            if not trusted:
                # Yaw calibration missing or still poor: the bias state must not absorb
                # calibration errors, and heading leans more on GNSS course.
                self.ekf.freeze_gyro_bias()
            self.ekf.predict(omega, 0.0, dt, q_scale=1.0,
                             heading_q_scale=1.0 if trusted else (9.0 if calibrated else 100.0))

        # ---- 10 Hz tick: average the samples since the last tick
        self._acc_sum = acc if self._n_sum == 0 else self._acc_sum + acc
        self._gyr_sum = gyro if self._n_sum == 0 else self._gyr_sum + gyro
        self._n_sum += 1
        if self._next_tick is not None and t < self._next_tick - 0.5 * self.cfg.feature_dt:
            if self.ekf.initialised:
                self._display_off = self.deficit.display_offset(dt)
            return
        acc_t = self._acc_sum / self._n_sum
        gyr_t = self._gyr_sum / self._n_sum
        self._n_sum = 0
        nt = (self._next_tick or t) + self.cfg.feature_dt
        self._next_tick = nt if nt > t else t + self.cfg.feature_dt   # tolerate jitter, resync after gaps
        self._tick(t, acc_t, gyr_t, omega, calibrated, dt)

    def _tick(self, t: float, acc: np.ndarray, gyro: np.ndarray, omega: float, calibrated: bool, dt: float) -> None:
        # Network features + inference (10 Hz feature stream, 2 Hz inference).
        self.buf.append(self.features.push(acc, gyro))
        self.n_feat += 1
        if self.model is not None and len(self.buf) == WINDOW and self.n_feat % self.cfg.infer_every == 0:
            y = self.model(np.asarray(self.buf))
            self.ml = {
                "speed": float(y[0]),
                "std": float(math.sqrt(math.exp(y[1]) * self.cfg.speed_var_scale)),
                "p_stationary": float(1 / (1 + math.exp(-y[2]))),
                "p_shock": float(1 / (1 + math.exp(-y[3]))),
                "p_handling": float(1 / (1 + math.exp(-y[4]))),
            }

        # High-passed acceleration for the lateral-axis (NHC) calibration.
        if self._acc_lp is None:
            self._acc_lp = acc.copy()
        self._acc_lp += 0.06 * (acc - self._acc_lp)
        acc_hp = acc - self._acc_lp

        if not self.ekf.initialised:
            return
        mode = self.deficit.step(t)

        # AI outage speed tracker: one step per second.
        tracker_step = (self.tracker is not None and self.cfg.use_tracker and len(self.buf) >= BLOCK
                        and self.n_feat % BLOCK == 0)
        if tracker_step:
            self.track_out = self.tracker.step(block_from_window(np.asarray(self.buf)))

        # Stationary: the network must be confident AND the tracker must agree the car is slow.
        stationary = (self.ml["p_stationary"] > self.cfg.stationary_threshold
                      and (not np.isfinite(self.track_out[0]) or self.track_out[0] < 1.0)
                      and self.ekf.x[3] < 2.0)
        if self.cfg.use_zupt and stationary and self.model is not None:
            self.ekf.update_zupt()
            if calibrated and abs(omega - self.ekf.x[4]) < 0.05:   # ZARU only when the gyro is quiet
                self.ekf.update_zaru(omega)
        elif (tracker_step and np.isfinite(self.track_out[0]) and self.deficit.last_good_fix_t is not None
              and t - self.deficit.last_good_fix_t > 1.5):
            # between fixes and during outages the anchored AI tracker drives speed
            std = math.sqrt(math.exp(self.track_out[1]) * self.cfg.tracker_var_scale)
            self.ekf.update_speed(self.track_out[0], max(self.cfg.speed_std_floor, std))
        elif (self.cfg.use_ml_speed and not (self.tracker is not None and self.cfg.use_tracker)
              and np.isfinite(self.ml["speed"]) and self.n_feat % self.cfg.infer_every == 0):
            if self.ml["p_shock"] < self.cfg.shock_threshold:
                std = self.ml["std"] if self.cfg.use_ml_variance else 1.5
                self.ekf.update_speed(self.ml["speed"], max(self.cfg.speed_std_floor, std))

        if self.cfg.use_nhc and calibrated:
            if mode == NavMode.GNSS_AIDED:
                self.calib.push_lateral(acc_hp, self.ekf.x[3], omega)
            a_lat = self.calib.lateral_acc(acc_hp)
            if np.isfinite(a_lat) and self.n_feat % 2 == 0:
                self.ekf.update_nhc(a_lat, omega)

        if self.cfg.map_matcher is not None:
            if mode == NavMode.GNSS_AIDED:
                self.cfg.map_matcher.reset()
            else:
                self.cfg.map_matcher.constrain(self.ekf, t)

        self._display_off = self.deficit.display_offset(dt)

    def push_vehicle_imu(self, t: float, a_fwd: float, a_lat: float, yaw_rate: float, speed_hint: float | None = None) -> None:
        """External IMU already in the vehicle frame (e.g. FOG/tactical IMU at 100-200 Hz)."""
        dt = 0.0 if self.t is None else max(0.0, t - self.t)
        self.t = t
        if not self.ekf.initialised:
            return
        self.deficit.step(t)
        self.ekf.predict(yaw_rate, a_fwd, dt)
        if self.cfg.use_nhc and abs(yaw_rate) > 0.03:
            self.ekf.update_nhc(a_lat, yaw_rate)
        if speed_hint is not None and np.isfinite(speed_hint):
            self.ekf.update_speed(speed_hint, 0.5)
        if self.cfg.map_matcher is not None and self.deficit.mode != NavMode.GNSS_AIDED:
            self.cfg.map_matcher.constrain(self.ekf, t)

    # ----------------------------------------------------------------- GNSS
    def push_gnss(self, t: float, lat: float, lon: float, speed: float | None = None,
                  course_deg: float | None = None, accuracy_m: float | None = None,
                  satellites: float | None = None) -> bool:
        if not (np.isfinite(lat) and np.isfinite(lon)):
            return False
        if self.origin is None:
            self.origin = (float(lat), float(lon))
            mm = self.cfg.map_matcher
            if mm is not None and mm.graph.origin != self.origin:
                mm.graph = mm.graph.to_enu_of(self.origin)
        e, n = latlon_to_enu(lat, lon, *self.origin)
        e, n = float(e), float(n)
        course_enu = float(compass_deg_to_enu_rad(course_deg)) if course_deg is not None and np.isfinite(course_deg) else float("nan")
        spd = float(speed) if speed is not None and np.isfinite(speed) else float("nan")

        quality = self.deficit.fix_quality_ok(accuracy_m, satellites)
        if not self.ekf.initialised:
            if quality:
                self.ekf.initialise(e, n, course_enu if np.isfinite(course_enu) else 0.0,
                                    spd if np.isfinite(spd) else 0.0,
                                    pos_std=max(3.0, accuracy_m or 5.0))
                self.deficit.on_fix(t, True)
                self.calib.push_fix(t, course_enu, spd)
                if self.tracker is not None and np.isfinite(spd):
                    self.tracker.reset(spd)
            return quality

        prev_mode = self.deficit.mode
        before = self.ekf.x[:2].copy()
        acc_std = accuracy_m if accuracy_m is not None and np.isfinite(accuracy_m) else 8.0
        # Recovering from an outage: the filter may be far off, so do not gate the first fixes.
        # Gate only when our own prediction is trustworthy (aided AND calibrated); with an
        # uncalibrated gyro a 100 m disagreement after 10 s is our error, not a GNSS outlier.
        gate = prev_mode == NavMode.GNSS_AIDED and self.calib.ready
        accepted = quality and self.ekf.update_position(e, n, acc_std, gate=gate)
        if quality:
            # course/speed calibration does not depend on the filter state
            self.calib.push_fix(t, course_enu, spd)
        if accepted:
            if self.tracker is not None and np.isfinite(spd):
                self.tracker.reset(spd)
            if np.isfinite(spd):
                self.ekf.update_speed(spd, self.cfg.ekf.gnss_speed_std, gate=prev_mode == NavMode.GNSS_AIDED, key="gnss_speed")
            if np.isfinite(course_enu) and np.isfinite(spd):
                self.ekf.update_gnss_course(course_enu, spd)
        self.deficit.on_fix(t, accepted)
        jump = self.ekf.x[:2] - before
        if accepted and (prev_mode != NavMode.GNSS_AIDED or float(np.hypot(*jump)) > 5.0):
            # hide the correction from the display: the icon glides instead of jumping
            self.deficit.start_blend(float(jump[0]), float(jump[1]))
        return accepted

    # ---------------------------------------------------------------- output
    def state(self) -> dict:
        s = self.ekf.snapshot()
        s["mode"] = self.deficit.mode.value
        s["calibrated"] = self.calib.ready
        s["ml"] = dict(self.ml)
        if self.origin is not None:
            lat, lon = enu_to_latlon(s["east"], s["north"], *self.origin)
            dlat, dlon = enu_to_latlon(s["east"] + self._display_off[0], s["north"] + self._display_off[1], *self.origin)
            s.update(lat=float(lat), lon=float(lon), display_lat=float(dlat), display_lon=float(dlon))
        s["course_deg"] = float(enu_rad_to_compass_deg(s["heading"]))
        return s
