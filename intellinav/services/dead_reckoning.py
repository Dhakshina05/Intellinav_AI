"""
Inertial Dead Reckoning Service (Phase 5).

Scientific rules enforced here:
1. During a simulated GNSS outage [outage_start_sec, outage_end_sec], position
   propagation uses ONLY ML-predicted speed (from Phase 4) and aligned
   gyroscope yaw rate (from Phase 3). Reference GNSS coordinates and reference
   speed are NEVER used during outage propagation.
2. Pre-outage GNSS fixes (when available in the dataset) provide only the
   initial position and initial heading at the start of the outage—matching real
   in-vehicle navigation before entering a tunnel or urban canyon.
3. Reference GNSS coordinates are used strictly after propagation to measure
   horizontal position drift when available.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6378137.0


class DeadReckoningError(ValueError):
    """Raised when dead reckoning inputs, outage bounds, or prerequisites are invalid."""


def latlon_to_enu(
    lat: np.ndarray,
    lon: np.ndarray,
    lat0: float,
    lon0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 latitude/longitude degrees into local East-North meters."""
    lat0_rad = math.radians(float(lat0))
    dlat_rad = np.radians(lat.astype(float) - float(lat0))
    dlon_rad = np.radians(lon.astype(float) - float(lon0))
    east_m = dlon_rad * EARTH_RADIUS_M * math.cos(lat0_rad)
    north_m = dlat_rad * EARTH_RADIUS_M
    return east_m, north_m


def enu_to_latlon(
    east_m: np.ndarray,
    north_m: np.ndarray,
    lat0: float,
    lon0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert local East-North meters back to latitude/longitude degrees."""
    lat0_rad = math.radians(float(lat0))
    lat = float(lat0) + np.degrees(north_m.astype(float) / EARTH_RADIUS_M)
    cos_lat = max(1e-6, math.cos(lat0_rad))
    lon = float(lon0) + np.degrees(east_m.astype(float) / (EARTH_RADIUS_M * cos_lat))
    return lat, lon


def _estimate_initial_heading_math_rad(
    ref_east: np.ndarray | None,
    ref_north: np.ndarray | None,
    ref_heading_deg: np.ndarray | None,
    start_idx: int,
) -> tuple[float, str]:
    """
    Estimate initial ENU heading (radians CCW from +East) at start_idx using
    pre-outage GNSS history only (never looking beyond start_idx).
    """
    if ref_east is not None and ref_north is not None and start_idx >= 1:
        # Look backward up to 20 samples to find a reliable pre-outage displacement > 1.0 m
        for back in range(1, min(start_idx + 1, 25)):
            idx_prev = start_idx - back
            if np.isnan(ref_east[idx_prev]) or np.isnan(ref_north[idx_prev]):
                continue
            if np.isnan(ref_east[start_idx]) or np.isnan(ref_north[start_idx]):
                continue
            de = float(ref_east[start_idx] - ref_east[idx_prev])
            dn = float(ref_north[start_idx] - ref_north[idx_prev])
            if math.hypot(de, dn) >= 1.0:
                return math.atan2(dn, de), "pre_outage_gnss_displacement"

    if ref_heading_deg is not None and not np.isnan(ref_heading_deg[start_idx]):
        # Convert navigation bearing (0 deg = North, 90 deg = East) to ENU math angle (0 = East, 90 = North)
        bearing_deg = float(ref_heading_deg[start_idx])
        math_deg = 90.0 - bearing_deg
        return math.radians(math_deg), "pre_outage_gnss_bearing"

    return 0.0, "default_east"


def run_dead_reckoning(
    processed_dir: Path,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Propagate 2D vehicle trajectory using Phase 3 aligned gyroscope yaw rate
    and Phase 4 ML-predicted speed across a configurable GNSS outage window.
    """
    processed_dir = Path(processed_dir)
    imu_csv = processed_dir / "preprocessed_imu.csv"
    pred_csv = processed_dir / "predicted_speed.csv"

    if not imu_csv.is_file():
        raise DeadReckoningError(
            "Preprocessed IMU data not found. Run Phase 3 IMU Preprocessing first."
        )
    if not pred_csv.is_file():
        raise DeadReckoningError(
            "ML predicted speed not found. Train a model and run 'Predict Active Trip' in Phase 4 first."
        )

    imu_df = pd.read_csv(imu_csv)
    pred_df = pd.read_csv(pred_csv)

    if "t_sec" not in imu_df.columns or "gyro_aligned_z" not in imu_df.columns:
        raise DeadReckoningError(
            "Preprocessed IMU file is missing required 't_sec' or 'gyro_aligned_z' columns. Re-run Phase 3."
        )
    if "t_sec" not in pred_df.columns or "pred_speed_ms" not in pred_df.columns:
        raise DeadReckoningError(
            "Predicted speed file is missing required 't_sec' or 'pred_speed_ms' columns. Re-run Phase 4."
        )

    imu_df = imu_df.copy()
    pred_df = pred_df.copy()
    imu_df["t_sec"] = pd.to_numeric(imu_df["t_sec"], errors="coerce")
    pred_df["t_sec"] = pd.to_numeric(pred_df["t_sec"], errors="coerce")

    t_imu = imu_df["t_sec"].to_numpy(dtype=float)
    if len(t_imu) < 4 or not np.all(np.isfinite(t_imu)) or t_imu[0] < 0.0 or np.any(np.diff(t_imu) <= 0):
        raise DeadReckoningError(
            "Preprocessed IMU timestamps must start at >= 0.0 s and increase monotonically. "
            "Re-run Phase 3 IMU Preprocessing and Phase 4 Predict Active Trip."
        )

    t_pred = pred_df["t_sec"].to_numpy(dtype=float)
    if not np.all(np.isfinite(t_pred)):
        raise DeadReckoningError(
            "Predicted speed file contains invalid/missing timestamps. Re-run Phase 4 Predict Active Trip."
        )

    # Align Phase 3 IMU and Phase 4 predicted speed by exact timestamp (never by mismatched row index)
    if len(imu_df) != len(pred_df) or not np.allclose(t_imu, t_pred, atol=1e-4, rtol=0.0):
        imu_df["_t_key"] = np.round(t_imu, 6)
        pred_df["_t_key"] = np.round(t_pred, 6)
        pred_dedup = pred_df.sort_values("_t_key", kind="mergesort").drop_duplicates(
            subset=["_t_key"], keep="first"
        )
        merged = imu_df.merge(
            pred_dedup[["_t_key", "pred_speed_ms"]],
            on="_t_key",
            how="inner",
            suffixes=("", "_pred"),
        )
        if len(merged) < 4 or len(merged) < int(0.5 * len(imu_df)):
            raise DeadReckoningError(
                f"Timestamp mismatch between preprocessed IMU ({len(imu_df)} rows) and predicted speed ({len(pred_df)} rows). "
                "Re-run Phase 4 'Predict Active Trip' on the current preprocessed IMU dataset."
            )
        imu_df = merged.drop(columns=["_t_key"]).reset_index(drop=True)
        pred_df = pd.DataFrame(
            {
                "t_sec": imu_df["t_sec"].to_numpy(dtype=float),
                "pred_speed_ms": pd.to_numeric(imu_df["pred_speed_ms"], errors="coerce").to_numpy(dtype=float),
            }
        )

    t_sec = imu_df["t_sec"].to_numpy(dtype=float)
    n = len(t_sec)
    if n < 4:
        raise DeadReckoningError("At least 4 aligned samples are required for dead reckoning.")

    t_min = float(t_sec[0])
    t_max = float(t_sec[-1])
    duration = t_max - t_min

    opts = options or {}
    default_start = round(t_min + 0.25 * duration, 2)
    default_end = round(t_min + 0.75 * duration, 2)
    outage_start = float(opts.get("outage_start_sec", default_start))
    outage_end = float(opts.get("outage_end_sec", default_end))
    gyro_yaw_sign = int(opts.get("gyro_yaw_sign", 1))
    apply_zupt = bool(opts.get("apply_zupt", True))
    manual_heading_deg = opts.get("initial_heading_deg")

    if gyro_yaw_sign not in (-1, 1):
        raise DeadReckoningError("gyro_yaw_sign must be either 1 or -1.")
    if not math.isfinite(outage_start) or not math.isfinite(outage_end):
        raise DeadReckoningError("Outage start and end times must be finite numbers in seconds.")
    if outage_start < t_min or outage_end > t_max or outage_start >= outage_end:
        raise DeadReckoningError(
            f"Outage window [{outage_start:.2f}, {outage_end:.2f}] s must lie within trip bounds "
            f"[{t_min:.2f}, {t_max:.2f}] s with outage_start_sec < outage_end_sec."
        )

    # Strict outage-safe inputs: ML predicted speed + aligned gyroscope Z + stationary flag
    v_pred = pd.to_numeric(pred_df["pred_speed_ms"], errors="coerce").to_numpy(dtype=float)
    omega_z = pd.to_numeric(imu_df["gyro_aligned_z"], errors="coerce").to_numpy(dtype=float)
    zupt_flag = imu_df["stationary_flag"].to_numpy(dtype=int) if "stationary_flag" in imu_df.columns else np.zeros(n, dtype=int)

    if not np.all(np.isfinite(v_pred)) or not np.all(np.isfinite(omega_z)):
        raise DeadReckoningError(
            "Aligned IMU gyroscope or ML predicted speed contains missing/non-finite values. "
            "Re-run Phase 3 and Phase 4 cleanly."
        )

    if apply_zupt:
        v_used = np.where(zupt_flag == 1, 0.0, v_pred)
    else:
        v_used = v_pred.copy()

    # Optional reference coordinates for pre-outage initialization & post-hoc error evaluation
    has_ref_coords = bool(
        "ref_lat" in imu_df.columns
        and "ref_lon" in imu_df.columns
        and imu_df["ref_lat"].notna().sum() >= 2
        and imu_df["ref_lon"].notna().sum() >= 2
    )

    ref_east: np.ndarray | None = None
    ref_north: np.ndarray | None = None
    ref_lat: np.ndarray | None = None
    ref_lon: np.ndarray | None = None
    ref_valid_mask: np.ndarray | None = None
    lat0: float | None = None
    lon0: float | None = None

    # Determine outage indices first so pre-outage initialization never peeks past start_idx
    outage_mask = (t_sec >= outage_start) & (t_sec <= outage_end)
    valid_outage_mask = outage_mask & np.isfinite(omega_z) & np.isfinite(v_pred)
    outage_count = int(np.sum(valid_outage_mask))
    if outage_count < 2:
        raise DeadReckoningError(
            f"Selected outage window [{outage_start:.2f}, {outage_end:.2f}] s contains only {outage_count} valid "
            f"IMU/speed sample(s); at least 2 are required within trip bounds [{t_min:.2f}, {t_max:.2f}] s."
        )
    outage_indices = np.where(outage_mask)[0]
    start_idx = int(outage_indices[0])
    end_idx = int(outage_indices[-1])

    if has_ref_coords:
        raw_lat = pd.to_numeric(imu_df["ref_lat"], errors="coerce")
        raw_lon = pd.to_numeric(imu_df["ref_lon"], errors="coerce")
        ref_valid_mask = (raw_lat.notna() & raw_lon.notna()).to_numpy()

        # Origin is the first valid GNSS fix
        first_valid_idx = int(np.where(ref_valid_mask)[0][0])
        lat0 = float(raw_lat.iloc[first_valid_idx])
        lon0 = float(raw_lon.iloc[first_valid_idx])

        # Forward-fill ONLY within pre-outage [0 .. start_idx] so post-outage GNSS never leaks
        pre_lat = raw_lat.iloc[: start_idx + 1].ffill().bfill().to_numpy(dtype=float)
        pre_lon = raw_lon.iloc[: start_idx + 1].ffill().bfill().to_numpy(dtype=float)

        ref_lat = raw_lat.to_numpy(dtype=float)
        ref_lon = raw_lon.to_numpy(dtype=float)
        ref_east, ref_north = latlon_to_enu(
            np.where(np.isnan(ref_lat), lat0, ref_lat),
            np.where(np.isnan(ref_lon), lon0, ref_lon),
            lat0,
            lon0,
        )
        # Keep NaNs where original reference GNSS was missing, except pre-outage forward-filled
        pre_e, pre_n = latlon_to_enu(pre_lat, pre_lon, lat0, lon0)
        ref_east[: start_idx + 1] = pre_e
        ref_north[: start_idx + 1] = pre_n
        ref_east[start_idx + 1 :][~ref_valid_mask[start_idx + 1 :]] = np.nan
        ref_north[start_idx + 1 :][~ref_valid_mask[start_idx + 1 :]] = np.nan

    ref_heading_deg = (
        pd.to_numeric(imu_df["ref_heading_deg"], errors="coerce").to_numpy(dtype=float)
        if "ref_heading_deg" in imu_df.columns
        else None
    )

    gnss_available = ~outage_mask

    # Initialize trajectory arrays
    dr_east = np.zeros(n, dtype=float)
    dr_north = np.zeros(n, dtype=float)
    dr_heading_rad = np.zeros(n, dtype=float)

    if manual_heading_deg is not None and str(manual_heading_deg).strip() != "":
        # User enters navigation bearing (0=North, 90=East) -> convert to ENU math angle
        init_heading_rad = math.radians(90.0 - float(manual_heading_deg))
        heading_source = "manual_bearing_input"
    else:
        init_heading_rad, heading_source = _estimate_initial_heading_math_rad(
            ref_east, ref_north, ref_heading_deg, start_idx
        )

    # Pre-outage [0 .. start_idx]: GNSS is available (if reference exists, track GNSS; else stay at 0)
    if has_ref_coords and ref_east is not None and ref_north is not None:
        dr_east[: start_idx + 1] = ref_east[: start_idx + 1]
        dr_north[: start_idx + 1] = ref_north[: start_idx + 1]

    dr_heading_rad[: start_idx + 1] = init_heading_rad

    # Pure inertial dead reckoning from start_idx onward (through outage AND recovery,
    # showing pure INS drift unassisted by GNSS after outage_start_sec).
    for k in range(start_idx + 1, n):
        dt = float(t_sec[k] - t_sec[k - 1])
        if dt <= 0:
            dr_heading_rad[k] = dr_heading_rad[k - 1]
            dr_east[k] = dr_east[k - 1]
            dr_north[k] = dr_north[k - 1]
            continue

        avg_omega = 0.5 * (omega_z[k - 1] + omega_z[k])
        theta_k = dr_heading_rad[k - 1] + float(gyro_yaw_sign) * avg_omega * dt
        avg_theta = 0.5 * (dr_heading_rad[k - 1] + theta_k)
        avg_v = 0.5 * (v_used[k - 1] + v_used[k])

        dr_heading_rad[k] = theta_k
        dr_east[k] = dr_east[k - 1] + avg_v * math.cos(avg_theta) * dt
        dr_north[k] = dr_north[k - 1] + avg_v * math.sin(avg_theta) * dt

    # Compute traveled dead-reckoning distance during outage
    step_dists = np.hypot(
        np.diff(dr_east[start_idx : end_idx + 1]),
        np.diff(dr_north[start_idx : end_idx + 1]),
    )
    dr_outage_distance_m = float(np.sum(step_dists))

    # Output DataFrame
    out_df = pd.DataFrame(
        {
            "t_sec": t_sec,
            "gnss_available": gnss_available.astype(int),
            "dr_speed_ms": np.round(v_used, 4),
            "dr_heading_rad": np.round(dr_heading_rad, 6),
            "dr_east_m": np.round(dr_east, 4),
            "dr_north_m": np.round(dr_north, 4),
        }
    )

    outage_metrics = None
    if has_ref_coords and ref_east is not None and ref_north is not None and lat0 is not None and lon0 is not None:
        dr_lat, dr_lon = enu_to_latlon(dr_east, dr_north, lat0, lon0)
        pos_error = np.hypot(dr_east - ref_east, dr_north - ref_north)

        out_df["ref_east_m"] = np.round(ref_east, 4)
        out_df["ref_north_m"] = np.round(ref_north, 4)
        out_df["ref_lat"] = ref_lat
        out_df["ref_lon"] = ref_lon
        out_df["dr_lat"] = dr_lat
        out_df["dr_lon"] = dr_lon
        out_df["pos_error_m"] = np.round(pos_error, 4)

        outage_errs = pos_error[start_idx : end_idx + 1]
        valid_outage_errs = outage_errs[~np.isnan(outage_errs)]
        valid_ref_e = ref_east[start_idx : end_idx + 1]
        valid_ref_n = ref_north[start_idx : end_idx + 1]
        valid_ref_mask = (~np.isnan(valid_ref_e)) & (~np.isnan(valid_ref_n))

        if len(valid_outage_errs) >= 1:
            if int(np.sum(valid_ref_mask)) >= 2:
                ref_step_dists = np.hypot(
                    np.diff(valid_ref_e[valid_ref_mask]),
                    np.diff(valid_ref_n[valid_ref_mask]),
                )
                ref_outage_dist = float(np.sum(ref_step_dists))
            else:
                ref_outage_dist = 0.0
            end_err = float(valid_outage_errs[-1])
            drift_pct = (100.0 * end_err / ref_outage_dist) if ref_outage_dist >= 1.0 else None

            outage_metrics = {
                "outage_ate_rmse_m": round(float(np.sqrt(np.mean(valid_outage_errs**2))), 3),
                "outage_mae_m": round(float(np.mean(valid_outage_errs)), 3),
                "outage_max_error_m": round(float(np.max(valid_outage_errs)), 3),
                "outage_end_error_m": round(end_err, 3),
                "ref_outage_distance_m": round(ref_outage_dist, 2),
                "dr_outage_distance_m": round(dr_outage_distance_m, 2),
                "drift_pct_of_distance": round(drift_pct, 2) if drift_pct is not None else None,
            }

    out_df.to_csv(processed_dir / "dead_reckoning.csv", index=False)

    meta = {
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_count": int(n),
        "trip_duration_sec": round(duration, 2),
        "outage_start_sec": round(outage_start, 2),
        "outage_end_sec": round(outage_end, 2),
        "outage_duration_sec": round(outage_end - outage_start, 2),
        "outage_samples": int(np.sum(outage_mask)),
        "gyro_yaw_sign": gyro_yaw_sign,
        "apply_zupt": apply_zupt,
        "initial_heading_deg_nav": round((90.0 - math.degrees(init_heading_rad)) % 360.0, 2),
        "heading_source": heading_source,
        "has_reference_coordinates": has_ref_coords,
        "origin_lat_lon": [round(lat0, 7), round(lon0, 7)] if has_ref_coords and lat0 is not None and lon0 is not None else None,
        "dr_outage_distance_m": round(dr_outage_distance_m, 2),
        "outage_metrics": outage_metrics,
    }
    (processed_dir / "dead_reckoning_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


def load_dead_reckoning_status_and_series(
    processed_dir: Path,
    max_points: int = 1000,
) -> dict[str, Any]:
    """Load saved dead reckoning metadata and decimated trajectory series for UI plots."""
    processed_dir = Path(processed_dir)
    imu_ready = (processed_dir / "preprocessed_imu.csv").is_file()
    speed_ready = (processed_dir / "predicted_speed.csv").is_file()

    bounds = None
    if imu_ready:
        t_col = pd.to_numeric(
            pd.read_csv(processed_dir / "preprocessed_imu.csv", usecols=["t_sec"])["t_sec"],
            errors="coerce",
        )
        t_valid = t_col[t_col.notna()].to_numpy(dtype=float)
        t_valid = t_valid[np.isfinite(t_valid)]
        if len(t_valid) >= 2:
            t0, t1 = float(t_valid[0]), float(t_valid[-1])
            timestamps_valid = bool(t0 >= 0.0 and np.all(np.diff(t_valid) > 0))
            bounds = {
                "t_min": round(t0, 2),
                "t_max": round(t1, 2),
                "duration": round(t1 - t0, 2),
                "timestamps_valid": timestamps_valid,
            }

    meta_path = processed_dir / "dead_reckoning_meta.json"
    csv_path = processed_dir / "dead_reckoning.csv"
    if not meta_path.is_file() or not csv_path.is_file():
        return {
            "ready": False,
            "imu_ready": imu_ready,
            "speed_ready": speed_ready,
            "trip_bounds": bounds,
            "meta": None,
            "series": None,
        }

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if bounds and (
        not bounds["timestamps_valid"]
        or meta.get("outage_start_sec", -1) < bounds["t_min"]
        or meta.get("outage_end_sec", -1) > bounds["t_max"]
    ):
        return {
            "ready": False,
            "imu_ready": imu_ready,
            "speed_ready": speed_ready,
            "trip_bounds": bounds,
            "meta": None,
            "series": None,
        }
    chart_columns = {
        "t_sec",
        "gnss_available",
        "dr_east_m",
        "dr_north_m",
        "dr_speed_ms",
        "ref_east_m",
        "ref_north_m",
        "pos_error_m",
    }
    df = pd.read_csv(csv_path, usecols=lambda column: column in chart_columns)
    step = max(1, len(df) // max_points)
    v = df.iloc[::step].reset_index(drop=True)

    def _clean_list(col_name: str) -> list[float | None] | None:
        if col_name not in v.columns:
            return None
        return [None if pd.isna(x) else round(float(x), 3) for x in v[col_name]]

    series = {
        "t_sec": v["t_sec"].round(2).tolist(),
        "gnss_available": v["gnss_available"].astype(int).tolist(),
        "dr_east_m": _clean_list("dr_east_m"),
        "dr_north_m": _clean_list("dr_north_m"),
        "dr_speed_ms": _clean_list("dr_speed_ms"),
        "ref_east_m": _clean_list("ref_east_m"),
        "ref_north_m": _clean_list("ref_north_m"),
        "pos_error_m": _clean_list("pos_error_m"),
    }

    return {
        "ready": True,
        "imu_ready": imu_ready,
        "speed_ready": speed_ready,
        "trip_bounds": bounds,
        "meta": meta,
        "series": series,
    }
