"""
GNSS & INS Sensor Fusion Service using an Extended Kalman Filter (Phase 6).

State vector x = [East_m, North_m, heading_rad, speed_ms, gyro_bias_rad_s]^T

Scientific & outage rules:
1. During gnss_available == 0 (the simulated outage window), GNSS position
   measurement updates are strictly skipped. Only IMU/ML-speed propagation and
   ZUPT/ML-speed updates run, allowing position covariance P to grow naturally.
2. When gnss_available == 1 (pre-outage and post-recovery), the EKF fuses
   available GNSS East/North fixes using the Kalman gain K, bounding drift,
   recovering position smoothly, and updating heading & residual gyro bias.
3. No fabricated GNSS signals or future look-ahead are ever used during outages.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from intellinav.services.dead_reckoning import enu_to_latlon, latlon_to_enu


class SensorFusionError(ValueError):
    """Raised when EKF fusion prerequisites or parameters are invalid."""


def _wrap_angle(rad: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _estimate_trip_start_heading_rad(
    gnss_e: np.ndarray,
    gnss_n: np.ndarray,
    gnss_available: np.ndarray,
    valid_gnss_coords: np.ndarray,
    imu_df: pd.DataFrame,
    init_idx: int,
    fallback_nav_deg: float,
) -> float:
    """
    Estimate initial ENU heading (rad CCW from +East) at trip start `init_idx`
    using only pre-outage GNSS fixes, falling back to `fallback_nav_deg`.
    """
    pre_valid = gnss_available & valid_gnss_coords
    if pre_valid[init_idx]:
        for offset in range(1, 25):
            j = init_idx + offset
            if j >= len(gnss_e) or not gnss_available[j]:
                break
            if not valid_gnss_coords[j]:
                continue
            de = float(gnss_e[j] - gnss_e[init_idx])
            dn = float(gnss_n[j] - gnss_n[init_idx])
            if math.hypot(de, dn) >= 1.0:
                return _wrap_angle(math.atan2(dn, de))

    if "ref_heading_deg" in imu_df.columns:
        val = pd.to_numeric(imu_df["ref_heading_deg"].iloc[init_idx], errors="coerce")
        if pd.notna(val) and math.isfinite(float(val)):
            return _wrap_angle(math.radians(90.0 - float(val)))

    return _wrap_angle(math.radians(90.0 - fallback_nav_deg))


def run_ekf_fusion(
    processed_dir: Path,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Execute 5-state Extended Kalman Filter fusing IMU + ML speed + GNSS fixes.

    Parameters
    ----------
    options : dict, optional
        - gnss_noise_std_m: float (default 3.0)
        - speed_noise_std_ms: float (default 0.8)
        - gyro_noise_std_rad_s: float (default 0.03)
        - process_pos_noise_m: float (default 0.25)
        - gyro_bias_rw_std: float (default 0.002)
    """
    processed_dir = Path(processed_dir)
    imu_csv = processed_dir / "preprocessed_imu.csv"
    pred_csv = processed_dir / "predicted_speed.csv"
    dr_csv = processed_dir / "dead_reckoning.csv"
    dr_meta_path = processed_dir / "dead_reckoning_meta.json"

    if not imu_csv.is_file() or not pred_csv.is_file():
        raise SensorFusionError(
            "Preprocessed IMU and ML speed predictions are required. Complete Phases 3 and 4 first."
        )
    if not dr_csv.is_file() or not dr_meta_path.is_file():
        raise SensorFusionError(
            "Dead Reckoning results not found. Run Phase 5 Dead Reckoning first to define the outage window."
        )

    imu_df = pd.read_csv(imu_csv)
    pred_df = pd.read_csv(pred_csv)
    dr_df = pd.read_csv(dr_csv)
    dr_meta = json.loads(dr_meta_path.read_text(encoding="utf-8"))

    if (
        not dr_meta.get("has_reference_coordinates")
        or not dr_meta.get("origin_lat_lon")
        or "ref_lat" not in dr_df.columns
    ):
        raise SensorFusionError(
            "GNSS & INS Sensor Fusion requires mapped GNSS Latitude/Longitude coordinates in the dataset."
        )

    if len(imu_df) != len(dr_df) or len(pred_df) != len(dr_df):
        raise SensorFusionError(
            "Row count mismatch across preprocessed IMU, predicted speed, and dead reckoning files. "
            "Re-run Phase 4 Predict and Phase 5 Dead Reckoning."
        )
    if not np.allclose(imu_df["t_sec"], dr_df["t_sec"], atol=1e-4, rtol=0.0) or not np.allclose(
        pred_df["t_sec"], dr_df["t_sec"], atol=1e-4, rtol=0.0
    ):
        raise SensorFusionError(
            "Timestamp mismatch across preprocessed IMU, predicted speed, and dead reckoning files. "
            "Re-run Phase 4 Predict and Phase 5 Dead Reckoning."
        )

    opts = options or {}
    gnss_std_m = float(opts.get("gnss_noise_std_m", 3.0))
    speed_std_ms = float(opts.get("speed_noise_std_ms", 0.8))
    gyro_std_rads = float(opts.get("gyro_noise_std_rad_s", 0.03))
    proc_pos_std = float(opts.get("process_pos_noise_m", 0.25))
    bias_rw_std = float(opts.get("gyro_bias_rw_std", 0.002))

    for label, val in (
        ("gnss_noise_std_m", gnss_std_m),
        ("speed_noise_std_ms", speed_std_ms),
        ("gyro_noise_std_rad_s", gyro_std_rads),
        ("process_pos_noise_m", proc_pos_std),
        ("gyro_bias_rw_std", bias_rw_std),
    ):
        if not math.isfinite(val) or val <= 0:
            raise SensorFusionError(f"EKF parameter '{label}' must be a finite positive number.")

    t_sec = dr_df["t_sec"].to_numpy(dtype=float)
    n = len(t_sec)
    gnss_available = dr_df["gnss_available"].to_numpy(dtype=int) == 1
    outage_mask = ~gnss_available

    v_ml = pred_df["pred_speed_ms"].to_numpy(dtype=float)
    if "pred_speed_std_ms" in pred_df.columns:
        v_ml_std = pd.to_numeric(
            pred_df["pred_speed_std_ms"], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.all(np.isfinite(v_ml_std)) or np.any(v_ml_std < 0.0):
            raise SensorFusionError(
                "AI speed uncertainty values must be finite and non-negative. Re-run Phase 4 prediction."
            )
        ai_speed_uncertainty_used = True
    else:
        v_ml_std = np.zeros(n, dtype=float)
        ai_speed_uncertainty_used = False
    omega_z = imu_df["gyro_aligned_z"].to_numpy(dtype=float)
    zupt_flag = (
        imu_df["stationary_flag"].to_numpy(dtype=int)
        if "stationary_flag" in imu_df.columns
        else np.zeros(n, dtype=int)
    )
    if "vibration_event" in imu_df.columns:
        vibration_values = pd.to_numeric(
            imu_df["vibration_event"], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.all(np.isfinite(vibration_values)):
            raise SensorFusionError(
                "Vibration event flags contain non-numeric or non-finite values. Re-run Phase 3 preprocessing."
            )
        vibration_event = vibration_values > 0.5
    else:
        vibration_event = np.zeros(n, dtype=bool)
    vibration_rejected_count = 0
    gyro_yaw_sign = int(dr_meta.get("gyro_yaw_sign", 1))
    apply_zupt = bool(dr_meta.get("apply_zupt", True))

    origin_lat, origin_lon = dr_meta["origin_lat_lon"]
    raw_lat = pd.to_numeric(dr_df["ref_lat"], errors="coerce")
    raw_lon = pd.to_numeric(dr_df["ref_lon"], errors="coerce")
    valid_gnss_coords = (raw_lat.notna() & raw_lon.notna()).to_numpy()

    # Project available reference GNSS coordinates into ENU (keeping NaN where missing)
    gnss_e = np.full(n, np.nan, dtype=float)
    gnss_n = np.full(n, np.nan, dtype=float)
    if np.any(valid_gnss_coords):
        e_vals, n_vals = latlon_to_enu(
            raw_lat.to_numpy(dtype=float)[valid_gnss_coords],
            raw_lon.to_numpy(dtype=float)[valid_gnss_coords],
            origin_lat,
            origin_lon,
        )
        gnss_e[valid_gnss_coords] = e_vals
        gnss_n[valid_gnss_coords] = n_vals

    # Initial state at first valid pre-outage GNSS fix (or k=0)
    init_idx = int(np.where(valid_gnss_coords & gnss_available)[0][0]) if np.any(valid_gnss_coords & gnss_available) else 0
    e0 = float(gnss_e[init_idx]) if not np.isnan(gnss_e[init_idx]) else 0.0
    n0 = float(gnss_n[init_idx]) if not np.isnan(gnss_n[init_idx]) else 0.0
    theta0 = _estimate_trip_start_heading_rad(
        gnss_e=gnss_e,
        gnss_n=gnss_n,
        gnss_available=gnss_available,
        valid_gnss_coords=valid_gnss_coords,
        imu_df=imu_df,
        init_idx=init_idx,
        fallback_nav_deg=float(dr_meta.get("initial_heading_deg_nav", 90.0)),
    )
    raw_v0 = float(v_ml[0]) if np.isfinite(v_ml[0]) else 0.0
    v0 = 0.0 if (apply_zupt and zupt_flag[0] == 1) else max(0.0, raw_v0)

    # State x = [E, N, theta, v, b_z]
    x = np.array([e0, n0, theta0, v0, 0.0], dtype=float)
    P = np.diag([gnss_std_m**2, gnss_std_m**2, math.radians(15.0) ** 2, 2.0**2, 0.01**2])

    ekf_east = np.zeros(n, dtype=float)
    ekf_north = np.zeros(n, dtype=float)
    ekf_heading = np.zeros(n, dtype=float)
    ekf_speed = np.zeros(n, dtype=float)
    ekf_speed_noise_std = np.full(n, np.nan, dtype=float)
    ekf_pos_std = np.zeros(n, dtype=float)
    ekf_innovation = np.full(n, np.nan, dtype=float)

    H_vel = np.array([[0.0, 0.0, 0.0, 1.0, 0.0]], dtype=float)
    H_gnss = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    R_gnss = np.diag([gnss_std_m**2, gnss_std_m**2])

    for k in range(n):
        if k > 0:
            dt = float(t_sec[k] - t_sec[k - 1])
            if dt > 0:
                avg_omega = 0.5 * (omega_z[k - 1] + omega_z[k]) - x[4]
                dtheta = float(gyro_yaw_sign) * avg_omega * dt
                theta_mid = _wrap_angle(x[2] + 0.5 * dtheta)
                v_curr = max(0.0, x[3])

                # Nonlinear state prediction
                x_pred = x.copy()
                x_pred[0] = x[0] + v_curr * math.cos(theta_mid) * dt
                x_pred[1] = x[1] + v_curr * math.sin(theta_mid) * dt
                x_pred[2] = _wrap_angle(x[2] + dtheta)
                # x_pred[3] (speed) and x_pred[4] (bias) propagate as random walks

                # Jacobian F
                F = np.eye(5, dtype=float)
                F[0, 2] = -v_curr * math.sin(theta_mid) * dt
                F[0, 3] = math.cos(theta_mid) * dt
                F[1, 2] = v_curr * math.cos(theta_mid) * dt
                F[1, 3] = math.sin(theta_mid) * dt
                F[2, 4] = -float(gyro_yaw_sign) * dt

                Q = np.diag(
                    [
                        (proc_pos_std**2) * dt,
                        (proc_pos_std**2) * dt,
                        (gyro_std_rads**2) * dt,
                        (speed_std_ms**2) * max(dt, 0.05),
                        (bias_rw_std**2) * dt,
                    ]
                )
                x = x_pred
                P = F @ P @ F.T + Q

        # Measurement Update 1: ML Speed (or ZUPT=0 when stationary), always available in outages
        has_speed_meas = True
        if apply_zupt and zupt_flag[k] == 1:
            z_v = 0.0
            r_v = 0.05**2
        elif vibration_event[k]:
            has_speed_meas = False
            vibration_rejected_count += 1
        elif np.isfinite(v_ml[k]):
            z_v = max(0.0, float(v_ml[k]))
            r_v = speed_std_ms**2 + float(v_ml_std[k]) ** 2
        else:
            has_speed_meas = False

        if has_speed_meas:
            ekf_speed_noise_std[k] = math.sqrt(r_v)
            S_v = float((H_vel @ P @ H_vel.T)[0, 0] + r_v)
            K_v = (P @ H_vel.T) / S_v
            innov_v = z_v - float(x[3])
            x = x + (K_v[:, 0] * innov_v)
            x[2] = _wrap_angle(x[2])
            x[3] = max(0.0, x[3])
            I_KH_v = np.eye(5) - K_v @ H_vel
            P = I_KH_v @ P @ I_KH_v.T + r_v * (K_v @ K_v.T)

        # Measurement Update 2: GNSS Position Fix (ONLY when gnss_available[k] is True)
        if gnss_available[k] and valid_gnss_coords[k]:
            z_pos = np.array([gnss_e[k], gnss_n[k]], dtype=float)
            y_innov = z_pos - H_gnss @ x
            S_pos = H_gnss @ P @ H_gnss.T + R_gnss
            K_pos = P @ H_gnss.T @ np.linalg.inv(S_pos)
            x = x + K_pos @ y_innov
            x[2] = _wrap_angle(x[2])
            x[3] = max(0.0, x[3])
            I_KH = np.eye(5) - K_pos @ H_gnss
            # Joseph form keeps covariance symmetric positive-definite
            P = I_KH @ P @ I_KH.T + K_pos @ R_gnss @ K_pos.T
            ekf_innovation[k] = float(np.linalg.norm(y_innov))

        ekf_east[k] = x[0]
        ekf_north[k] = x[1]
        ekf_heading[k] = x[2]
        ekf_speed[k] = x[3]
        ekf_pos_std[k] = math.sqrt(max(0.0, float(P[0, 0] + P[1, 1])))

    ekf_lat, ekf_lon = enu_to_latlon(ekf_east, ekf_north, origin_lat, origin_lon)
    ekf_error = np.where(
        valid_gnss_coords,
        np.hypot(ekf_east - gnss_e, ekf_north - gnss_n),
        np.nan,
    )
    dr_error = (
        dr_df["pos_error_m"].to_numpy(dtype=float)
        if "pos_error_m" in dr_df.columns
        else np.full(n, np.nan)
    )

    out_df = pd.DataFrame(
        {
            "t_sec": t_sec,
            "gnss_available": gnss_available.astype(int),
            "ekf_east_m": np.round(ekf_east, 4),
            "ekf_north_m": np.round(ekf_north, 4),
            "ekf_lat": ekf_lat,
            "ekf_lon": ekf_lon,
            "ekf_heading_rad": np.round(ekf_heading, 6),
            "ekf_speed_ms": np.round(ekf_speed, 4),
            "ekf_speed_noise_std_ms": np.round(ekf_speed_noise_std, 4),
            "ekf_pos_std_m": np.round(ekf_pos_std, 4),
            "ekf_innovation_m": np.round(ekf_innovation, 4),
            "ekf_error_m": np.round(ekf_error, 4),
            "dr_error_m": np.round(dr_error, 4),
            "dr_east_m": dr_df["dr_east_m"],
            "dr_north_m": dr_df["dr_north_m"],
            "ref_east_m": gnss_e,
            "ref_north_m": gnss_n,
            "ref_lat": raw_lat,
            "ref_lon": raw_lon,
        }
    )
    out_df.to_csv(processed_dir / "ekf_fusion.csv", index=False)

    def _segment_stats(err_arr: np.ndarray, mask: np.ndarray) -> dict[str, float | None]:
        vals = err_arr[mask & (~np.isnan(err_arr))]
        if len(vals) == 0:
            return {"rmse_m": None, "mae_m": None, "max_m": None}
        return {
            "rmse_m": round(float(np.sqrt(np.mean(vals**2))), 3),
            "mae_m": round(float(np.mean(vals)), 3),
            "max_m": round(float(np.max(vals)), 3),
        }

    outage_indices = np.where(outage_mask)[0]
    if outage_indices.size > 0:
        end_out_idx = int(outage_indices[-1])
        post_mask = np.arange(n) > end_out_idx
    else:
        post_mask = np.zeros(n, dtype=bool)

    ekf_full = _segment_stats(ekf_error, np.ones(n, dtype=bool))
    dr_full = _segment_stats(dr_error, np.ones(n, dtype=bool))
    ekf_out = _segment_stats(ekf_error, outage_mask)
    dr_out = _segment_stats(dr_error, outage_mask)
    ekf_post = _segment_stats(ekf_error, post_mask)
    dr_post = _segment_stats(dr_error, post_mask)

    meta = {
        "fused_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_count": int(n),
        "outage_start_sec": dr_meta["outage_start_sec"],
        "outage_end_sec": dr_meta["outage_end_sec"],
        "motion_model": {
            "type": "planar_forward_vehicle_kinematics",
            "nonholonomic_lateral_velocity_m_s": 0.0,
            "constraint_method": "state parameterization with scalar forward speed and heading",
            "independent_lateral_velocity_measurement": False,
        },
        "parameters": {
            "gnss_noise_std_m": gnss_std_m,
            "speed_noise_std_ms": speed_std_ms,
            "gyro_noise_std_rad_s": gyro_std_rads,
            "process_pos_noise_m": proc_pos_std,
            "gyro_bias_rw_std": bias_rw_std,
            "ai_speed_uncertainty_used": ai_speed_uncertainty_used,
            "shock_event_speed_updates_rejected": vibration_rejected_count,
            "shock_event_rejection_enabled": "vibration_event" in imu_df.columns,
            "speed_uncertainty_method": (
                "per-sample prediction dispersion added to speed measurement variance"
                if ai_speed_uncertainty_used
                else "fixed speed_noise_std_ms; no model dispersion supplied"
            ),
        },
        "final_estimated_gyro_bias_rad_s": round(float(x[4]), 6),
        "peak_uncertainty_std_m": round(float(np.max(ekf_pos_std)), 3),
        "recovery_final_uncertainty_std_m": round(float(ekf_pos_std[-1]), 3),
        "metrics": {
            "full_trip": {"ekf": ekf_full, "dead_reckoning": dr_full},
            "outage_window": {"ekf": ekf_out, "dead_reckoning": dr_out},
            "post_recovery": {"ekf": ekf_post, "dead_reckoning": dr_post},
        },
    }
    (processed_dir / "ekf_fusion_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


def load_fusion_status_and_series(
    processed_dir: Path,
    max_points: int = 1000,
) -> dict[str, Any]:
    """Load EKF fusion prerequisites, metadata, and decimated plotting series."""
    processed_dir = Path(processed_dir)
    dr_ready = (processed_dir / "dead_reckoning.csv").is_file() and (
        processed_dir / "dead_reckoning_meta.json"
    ).is_file()
    dr_meta = (
        json.loads((processed_dir / "dead_reckoning_meta.json").read_text(encoding="utf-8"))
        if dr_ready
        else None
    )
    has_gnss = bool(dr_meta and dr_meta.get("has_reference_coordinates"))

    meta_path = processed_dir / "ekf_fusion_meta.json"
    csv_path = processed_dir / "ekf_fusion.csv"
    if not meta_path.is_file() or not csv_path.is_file():
        return {
            "ready": False,
            "dr_ready": dr_ready,
            "has_gnss_coordinates": has_gnss,
            "meta": None,
            "series": None,
        }

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chart_columns = {
        "t_sec",
        "gnss_available",
        "ekf_east_m",
        "ekf_north_m",
        "dr_east_m",
        "dr_north_m",
        "ref_east_m",
        "ref_north_m",
        "ekf_error_m",
        "dr_error_m",
        "ekf_pos_std_m",
        "ekf_innovation_m",
    }
    df = pd.read_csv(csv_path, usecols=lambda column: column in chart_columns)
    step = max(1, len(df) // max_points)
    v = df.iloc[::step].reset_index(drop=True)

    def _clean(col: str) -> list[float | None]:
        return [None if pd.isna(x) else round(float(x), 3) for x in v[col]]

    series = {
        "t_sec": v["t_sec"].round(2).tolist(),
        "gnss_available": v["gnss_available"].astype(int).tolist(),
        "ekf_east_m": _clean("ekf_east_m"),
        "ekf_north_m": _clean("ekf_north_m"),
        "dr_east_m": _clean("dr_east_m"),
        "dr_north_m": _clean("dr_north_m"),
        "ref_east_m": _clean("ref_east_m"),
        "ref_north_m": _clean("ref_north_m"),
        "ekf_error_m": _clean("ekf_error_m"),
        "dr_error_m": _clean("dr_error_m"),
        "ekf_pos_std_m": _clean("ekf_pos_std_m"),
        "ekf_innovation_m": _clean("ekf_innovation_m"),
    }

    return {
        "ready": True,
        "dr_ready": dr_ready,
        "has_gnss_coordinates": has_gnss,
        "meta": meta,
        "series": series,
    }
