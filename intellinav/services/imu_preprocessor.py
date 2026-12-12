"""
IMU Preprocessing, Vibration/Noise Reduction & Orientation Alignment (Phase 3).

Scientific responsibilities:
1. Load the active configured dataset without ever using GNSS fields as live IMU inputs.
2. Normalize timestamps into monotonic elapsed seconds and handle missing samples.
3. Detect vibration/noise levels and stationary (ZUPT) intervals.
4. Apply configurable noise reduction (SciPy Butterworth zero-phase low-pass,
   Savitzky-Golay, or moving average) respecting Nyquist constraints.
5. Estimate gyroscope zero-rate bias during stationary intervals (when detected).
6. Align phone accelerometer & gyroscope measurements from arbitrary tilted
   phone coordinates into a gravity-leveled frame (plus optional yaw offset),
   and remove gravity to obtain linear horizontal/vertical acceleration.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal

from intellinav.services.dataset_loader import (
    DatasetValidationError,
    _detect_speed_unit_mismatch,
    load_active_dataset_config,
    read_tabular_file,
    repair_and_normalize_timestamps,
    resolve_dataset_path,
)

STANDARD_GRAVITY = 9.80665


class IMUPreprocessingError(ValueError):
    """Raised when IMU preprocessing parameters or input data are invalid."""


def _parse_and_normalize_timestamps(
    df: pd.DataFrame,
    timestamp_col: str,
    time_unit: str,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """
    Parse timestamps, unwrap logger resets, sort ascending, deduplicate,
    and convert to strictly monotonic relative seconds starting at 0.0.
    """
    try:
        df_clean, t_sec, diag = repair_and_normalize_timestamps(
            df, timestamp_col=timestamp_col, time_unit=time_unit, min_valid_rows=4
        )
    except DatasetValidationError as exc:
        raise IMUPreprocessingError(str(exc)) from exc
    return df_clean, t_sec, diag


def _clean_numeric_series(df: pd.DataFrame, col_name: str) -> tuple[np.ndarray, int]:
    """Extract numeric array from DataFrame column and linearly interpolate missing entries."""
    series = pd.to_numeric(df[col_name], errors="coerce")
    missing_count = int(series.isna().sum())
    if missing_count == len(series):
        raise IMUPreprocessingError(f"Column '{col_name}' contains only missing/non-numeric values.")
    if missing_count > 0:
        series = series.interpolate(method="linear", limit_direction="both")
    return series.to_numpy(dtype=float), missing_count


def _rotation_matrix_align_a_to_b(vec_a: np.ndarray, vec_b: np.ndarray) -> np.ndarray:
    """
    Compute 3x3 rotation matrix R such that R @ normalize(vec_a) == normalize(vec_b)
    using Rodrigues' rotation formula.
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a < 1e-9 or norm_b < 1e-9:
        return np.eye(3, dtype=float)

    a = vec_a / norm_a
    b = vec_b / norm_b
    v = np.cross(a, b)
    c = float(np.dot(a, b))

    # Parallel vectors
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3, dtype=float)
        # 180-degree rotation around an orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        k = np.array(
            [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
            dtype=float,
        )
        return np.eye(3) + 2.0 * (k @ k)

    k = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=float,
    )
    return np.eye(3) + k + (k @ k) * (1.0 / (1.0 + c))


def _yaw_rotation_matrix(yaw_deg: float) -> np.ndarray:
    """Compute 3x3 rotation matrix around the vertical Z axis by yaw_deg."""
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _wrap_degrees(angle_deg: np.ndarray | float) -> np.ndarray | float:
    """Wrap degrees to [-180, 180)."""
    return (np.asarray(angle_deg) + 180.0) % 360.0 - 180.0


def _apply_filter(
    data: np.ndarray,
    fs: float,
    method: str,
    cutoff_hz: float,
    order: int,
    window_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Smooth a (N, 3) IMU array using the chosen denoising filter.

    Respects Nyquist frequency limits for Butterworth filtering.
    """
    n_samples = data.shape[0]
    if method == "none" or n_samples < 6:
        return data.copy(), {"applied_method": "none", "effective_cutoff_hz": None}

    if method == "butterworth":
        nyquist = 0.5 * fs
        # Clamp cutoff safely below Nyquist so sosfiltfilt stays numerically stable
        max_safe_cutoff = max(0.2, 0.45 * fs)
        effective_cutoff = min(cutoff_hz, max_safe_cutoff)
        if effective_cutoff >= nyquist:
            effective_cutoff = 0.8 * nyquist

        sos = signal.butter(order, effective_cutoff / nyquist, btype="low", output="sos")
        # sosfiltfilt requires minimum padding length; fall back to sosfilt if very short
        if n_samples > 3 * (2 * order + 1):
            filtered = signal.sosfiltfilt(sos, data, axis=0)
        else:
            filtered = signal.sosfilt(sos, data, axis=0)
        return filtered, {
            "applied_method": "butterworth",
            "effective_cutoff_hz": round(effective_cutoff, 3),
            "nyquist_hz": round(nyquist, 3),
            "order": order,
        }

    if method == "savgol":
        win = min(window_size, n_samples if n_samples % 2 == 1 else n_samples - 1)
        win = max(5, win)
        if win % 2 == 0:
            win -= 1
        poly = min(2, win - 1)
        filtered = signal.savgol_filter(data, window_length=win, polyorder=poly, axis=0)
        return filtered, {"applied_method": "savgol", "window_size": win, "polyorder": poly}

    if method == "moving_avg":
        win = max(3, min(window_size, n_samples))
        kernel = np.ones(win, dtype=float) / float(win)
        filtered = np.column_stack(
            [np.convolve(data[:, i], kernel, mode="same") for i in range(data.shape[1])]
        )
        return filtered, {"applied_method": "moving_avg", "window_size": win}

    raise IMUPreprocessingError(
        f"Unsupported filter method '{method}'. Choose 'butterworth', 'savgol', 'moving_avg', or 'none'."
    )


def preprocess_dataframe_with_config(
    df: pd.DataFrame,
    dataset_cfg: dict[str, Any],
    options: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Run IMU denoising, gyro bias removal, and orientation alignment on a DataFrame
    using a validated dataset configuration dictionary (purely in-memory).
    """
    opts = options or {}
    filter_method = str(opts.get("filter_method", "butterworth")).lower()
    cutoff_hz = float(opts.get("cutoff_hz", 2.0))
    filter_order = int(opts.get("filter_order", 4))
    window_size = int(opts.get("window_size", 7))
    align_orientation = bool(opts.get("align_orientation", True))
    gravity_source = str(opts.get("gravity_source", "auto")).lower()
    yaw_offset_deg = float(opts.get("yaw_offset_deg", 0.0))
    yaw_alignment_mode = str(opts.get("yaw_alignment_mode", "manual")).lower()
    compass_calibration_duration_sec = float(opts.get("compass_calibration_duration_sec", 10.0))
    compass_min_speed_ms = float(opts.get("compass_min_speed_ms", 3.0))
    remove_gyro_bias = bool(opts.get("remove_gyro_bias", True))

    if cutoff_hz <= 0:
        raise IMUPreprocessingError("Cutoff frequency (cutoff_hz) must be positive.")
    if not (1 <= filter_order <= 8):
        raise IMUPreprocessingError("Filter order must be between 1 and 8.")
    if window_size < 3:
        raise IMUPreprocessingError("Window size must be at least 3 samples.")
    if gravity_source not in {"auto", "lpf", "mapped"}:
        raise IMUPreprocessingError("gravity_source must be 'auto', 'lpf', or 'mapped'.")
    if yaw_alignment_mode not in {"manual", "compass_to_drive"}:
        raise IMUPreprocessingError(
            "yaw_alignment_mode must be 'manual' or 'compass_to_drive'."
        )
    if not math.isfinite(yaw_offset_deg):
        raise IMUPreprocessingError("yaw_offset_deg must be a finite number.")
    if (
        not math.isfinite(compass_calibration_duration_sec)
        or not 1.0 <= compass_calibration_duration_sec <= 60.0
    ):
        raise IMUPreprocessingError(
            "compass_calibration_duration_sec must be between 1 and 60 seconds."
        )
    if not math.isfinite(compass_min_speed_ms) or compass_min_speed_ms < 0:
        raise IMUPreprocessingError("compass_min_speed_ms must be a finite non-negative number.")

    mapping = dataset_cfg["mapping"]
    time_unit = dataset_cfg["options"].get("time_unit", "ms")
    speed_unit = dataset_cfg["options"].get("speed_unit", "kmh")

    # 1. Timestamps: parse, unwrap clock resets, sort ascending, deduplicate, normalize to t=0.0
    df, t_sec, timestamp_diag = _parse_and_normalize_timestamps(
        df, mapping["timestamp"], time_unit
    )

    dt = np.diff(t_sec)
    positive_dt = dt[dt > 0]
    if len(positive_dt) == 0:
        raise IMUPreprocessingError("Timestamps do not advance; cannot compute sampling frequency.")
    median_dt = float(np.median(positive_dt))
    dt_target = round(median_dt, 4) if median_dt >= 1e-3 else median_dt
    max_dt = float(np.max(dt))

    # 2. Extract raw accelerometer & gyroscope (strictly IMU-only inputs)
    missing_counts: dict[str, int] = {}
    acc_cols = [mapping["acc_x"], mapping["acc_y"], mapping["acc_z"]]
    gyro_cols = [mapping["gyro_x"], mapping["gyro_y"], mapping["gyro_z"]]

    acc_arrays = []
    for col in acc_cols:
        arr, miss = _clean_numeric_series(df, col)
        acc_arrays.append(arr)
        missing_counts[col] = miss
    acc_raw = np.column_stack(acc_arrays)

    gyro_arrays = []
    for col in gyro_cols:
        arr, miss = _clean_numeric_series(df, col)
        gyro_arrays.append(arr)
        missing_counts[col] = miss
    gyro_raw = np.column_stack(gyro_arrays)

    mag_keys = ("mag_x", "mag_y", "mag_z")
    mapped_mag_keys = [key for key in mag_keys if mapping.get(key)]
    if mapped_mag_keys and len(mapped_mag_keys) != len(mag_keys):
        if yaw_alignment_mode == "compass_to_drive":
            raise IMUPreprocessingError(
                "Compass yaw calibration requires all three mapped magnetometer columns (mag_x, mag_y, mag_z)."
            )
    has_mapped_magnetometer = len(mapped_mag_keys) == len(mag_keys)
    mag_raw = None
    if has_mapped_magnetometer:
        mag_arrays = []
        for key in mag_keys:
            col = mapping[key]
            arr, miss = _clean_numeric_series(df, col)
            mag_arrays.append(arr)
            missing_counts[col] = miss
        mag_raw = np.column_stack(mag_arrays)
    elif yaw_alignment_mode == "compass_to_drive":
        raise IMUPreprocessingError(
            "Compass yaw calibration requires mapped magnetometer X/Y/Z columns. "
            "Map these on the Dataset page first."
        )

    has_mapped_gravity = all(
        mapping.get(k) for k in ("gravity_x", "gravity_y", "gravity_z")
    )
    if gravity_source == "mapped" and not has_mapped_gravity:
        raise IMUPreprocessingError(
            "Requested 'mapped' gravity source, but gravity_x/y/z columns are not mapped in the active dataset."
        )
    mapped_g_raw = None
    if (gravity_source == "mapped") or (gravity_source == "auto" and has_mapped_gravity):
        g_cols = [mapping["gravity_x"], mapping["gravity_y"], mapping["gravity_z"]]
        mapped_g_raw = np.column_stack([_clean_numeric_series(df, c)[0] for c in g_cols])

    # Extract reference fields before uniform resampling so nearest-neighbor lookup stays exact
    unit_diag = _detect_speed_unit_mismatch(df, mapping, speed_unit, t_sec)
    effective_speed_unit = unit_diag["effective_speed_unit"]

    resample_uniform = bool(opts.get("resample_uniform", True))
    is_already_uniform = bool(np.allclose(dt, dt_target, atol=1e-4, rtol=0.0))
    raw_row_count = int(len(t_sec))
    if resample_uniform and not is_already_uniform and max_dt <= 5.0 and dt_target > 0:
        t_uniform = np.arange(0.0, t_sec[-1] + 1e-9, dt_target, dtype=float)
        t_uniform = t_uniform[t_uniform <= t_sec[-1] + 1e-6]
        if len(t_uniform) >= 4:
            acc_raw = np.column_stack(
                [np.interp(t_uniform, t_sec, acc_raw[:, i]) for i in range(3)]
            )
            gyro_raw = np.column_stack(
                [np.interp(t_uniform, t_sec, gyro_raw[:, i]) for i in range(3)]
            )
            if mapped_g_raw is not None:
                mapped_g_raw = np.column_stack(
                    [np.interp(t_uniform, t_sec, mapped_g_raw[:, i]) for i in range(3)]
                )
            if mag_raw is not None:
                mag_raw = np.column_stack(
                    [np.interp(t_uniform, t_sec, mag_raw[:, i]) for i in range(3)]
                )
            # Nearest-neighbor index for discrete/reference columns (never interpolate GNSS coords)
            idx_left = np.clip(np.searchsorted(t_sec, t_uniform, side="left"), 0, raw_row_count - 1)
            idx_prev = np.clip(idx_left - 1, 0, raw_row_count - 1)
            choose_prev = np.abs(t_uniform - t_sec[idx_prev]) <= np.abs(t_sec[idx_left] - t_uniform)
            nearest_idx = np.where(choose_prev, idx_prev, idx_left)
            df = df.iloc[nearest_idx].reset_index(drop=True)
            t_sec = t_uniform
            median_dt = float(dt_target)
            timestamp_diag["resampled_uniform"] = True
            timestamp_diag["resampling_skipped_reason"] = None
        else:
            timestamp_diag["resampled_uniform"] = False
            timestamp_diag["resampling_skipped_reason"] = "too_few_uniform_samples"
    else:
        timestamp_diag["resampled_uniform"] = False
        if is_already_uniform:
            timestamp_diag["resampling_skipped_reason"] = "already_uniform"
        elif max_dt > 5.0:
            timestamp_diag["resampling_skipped_reason"] = f"large_time_gap_{max_dt:.2f}s"
        else:
            timestamp_diag["resampling_skipped_reason"] = "disabled"

    timestamp_diag["raw_row_count"] = raw_row_count
    timestamp_diag["final_row_count"] = int(len(t_sec))
    timestamp_diag["sampling_interval_sec"] = round(median_dt, 4)
    timestamp_diag["t_max_sec"] = round(float(t_sec[-1]), 3)
    timestamp_diag["strictly_monotonic"] = bool(np.all(np.diff(t_sec) > 0))
    if not timestamp_diag["strictly_monotonic"] or float(t_sec[-1]) <= 0.0:
        raise IMUPreprocessingError("Preprocessed timestamps must be strictly monotonic with positive duration.")

    fs = 1.0 / median_dt

    # 3. Denoise / reduce vibration noise
    acc_filt, acc_filter_info = _apply_filter(
        acc_raw, fs=fs, method=filter_method, cutoff_hz=cutoff_hz, order=filter_order, window_size=window_size
    )
    gyro_filt, gyro_filter_info = _apply_filter(
        gyro_raw, fs=fs, method=filter_method, cutoff_hz=cutoff_hz, order=filter_order, window_size=window_size
    )

    # Vibration & noise residual metrics (high-frequency content removed by filter)
    acc_residual = acc_raw - acc_filt
    gyro_residual = gyro_raw - gyro_filt
    acc_noise_rms = float(np.sqrt(np.mean(np.sum(acc_residual**2, axis=1))))
    gyro_noise_rms = float(np.sqrt(np.mean(np.sum(gyro_residual**2, axis=1))))

    acc_res_norm = np.linalg.norm(acc_residual, axis=1)
    res_std = float(np.std(acc_res_norm)) if len(acc_res_norm) > 1 else 0.0
    vibration_spike_count = int(np.sum(acc_res_norm > (float(np.mean(acc_res_norm)) + 3.0 * res_std))) if res_std > 1e-9 else 0
    residual_median = float(np.median(acc_res_norm))
    residual_mad = float(np.median(np.abs(acc_res_norm - residual_median)))
    vibration_threshold = max(0.5, residual_median + 6.0 * 1.4826 * residual_mad)
    vibration_event = acc_res_norm > vibration_threshold
    vibration_window = max(3, int(round(fs)))
    acc_vibration_rms = np.sqrt(
        pd.Series(acc_res_norm**2).rolling(vibration_window, min_periods=1).mean().to_numpy()
    )

    # 4. Stationary / ZUPT detection & gyro zero-rate bias estimation
    acc_mag = np.linalg.norm(acc_filt, axis=1)
    gyro_mag = np.linalg.norm(gyro_filt, axis=1)
    stationary_mask = (np.abs(acc_mag - STANDARD_GRAVITY) < 0.45) & (gyro_mag < 0.05)
    stationary_count = int(np.sum(stationary_mask))

    if remove_gyro_bias and stationary_count >= 5:
        gyro_bias = np.mean(gyro_filt[stationary_mask], axis=0)
    else:
        gyro_bias = np.zeros(3, dtype=float)
    gyro_unbiased = gyro_filt - gyro_bias

    # 5. Phone orientation & gravity alignment handling
    if mapped_g_raw is not None:
        g_vec = mapped_g_raw
        used_gravity_mode = "mapped_gravity_columns"
    else:
        g_vec, _ = _apply_filter(
            acc_filt, fs=fs, method="butterworth", cutoff_hz=min(0.3, 0.2 * fs), order=2, window_size=window_size
        )
        used_gravity_mode = "low_pass_estimated_gravity"

    mean_gravity_phone = np.mean(g_vec, axis=0)
    mean_g_norm = float(np.linalg.norm(mean_gravity_phone))
    tilt_deg = 0.0
    if mean_g_norm > 1e-6:
        cos_tilt = np.clip(mean_gravity_phone[2] / mean_g_norm, -1.0, 1.0)
        tilt_deg = float(math.degrees(math.acos(abs(cos_tilt))))

    r_level = _rotation_matrix_align_a_to_b(
        mean_gravity_phone, np.array([0.0, 0.0, 1.0])
    )
    mag_level = (r_level @ mag_raw.T).T if mag_raw is not None else None
    compass_heading_deg = None
    if mag_level is not None:
        compass_heading_deg = np.mod(
            np.degrees(np.arctan2(-mag_level[:, 0], mag_level[:, 1])), 360.0
        )
    yaw_calibration: dict[str, Any] = {
        "mode": yaw_alignment_mode,
        "calibrated": False,
        "sample_count": 0,
        "circular_concentration": None,
        "calibration_window_sec": None,
        "median_horizontal_magnetic_field_ut": None,
    }

    if yaw_alignment_mode == "compass_to_drive":
        if not align_orientation:
            raise IMUPreprocessingError(
                "Compass yaw calibration requires align_orientation to be enabled."
            )
        if mag_level is None or compass_heading_deg is None:
            raise IMUPreprocessingError(
                "Compass yaw calibration could not derive a valid leveled magnetometer signal."
            )
        if not mapping.get("gnss_heading") or not mapping.get("gnss_speed"):
            raise IMUPreprocessingError(
                "Compass-to-driving-direction calibration requires mapped GNSS heading and speed columns."
            )

        horizontal_field = np.hypot(mag_level[:, 0], mag_level[:, 1])
        course_deg = np.mod(
            pd.to_numeric(df[mapping["gnss_heading"]], errors="coerce").to_numpy(dtype=float),
            360.0,
        )
        speed = pd.to_numeric(df[mapping["gnss_speed"]], errors="coerce").to_numpy(dtype=float)
        if effective_speed_unit == "kmh":
            speed = speed / 3.6

        calibration_mask = (
            (t_sec <= compass_calibration_duration_sec)
            & (speed >= compass_min_speed_ms)
            & np.isfinite(course_deg)
            & np.isfinite(compass_heading_deg)
            & np.isfinite(horizontal_field)
            & (horizontal_field >= 5.0)
            & (horizontal_field <= 100.0)
        )
        if mapping.get("gnss_accuracy"):
            accuracy = pd.to_numeric(
                df[mapping["gnss_accuracy"]], errors="coerce"
            ).to_numpy(dtype=float)
            calibration_mask &= np.isfinite(accuracy) & (accuracy <= 25.0)

        differences = np.deg2rad(
            _wrap_degrees(compass_heading_deg[calibration_mask] - course_deg[calibration_mask])
        )
        if len(differences) < 5:
            raise IMUPreprocessingError(
                "Compass yaw calibration needs at least 5 moving samples with valid magnetometer "
                "and GNSS course data in the calibration window. Increase the window or use manual yaw."
            )

        mean_sin = float(np.mean(np.sin(differences)))
        mean_cos = float(np.mean(np.cos(differences)))
        concentration = math.hypot(mean_sin, mean_cos)
        if concentration < 0.25:
            raise IMUPreprocessingError(
                "Compass-to-GNSS heading offsets are inconsistent in the calibration window. "
                "Check magnetometer calibration or use manual yaw."
            )

        yaw_offset_deg = float(math.degrees(math.atan2(mean_sin, mean_cos)))
        yaw_calibration = {
            "mode": yaw_alignment_mode,
            "calibrated": True,
            "sample_count": int(len(differences)),
            "circular_concentration": round(concentration, 4),
            "calibration_window_sec": compass_calibration_duration_sec,
            "median_horizontal_magnetic_field_ut": round(
                float(np.median(horizontal_field[calibration_mask])), 3
            ),
        }

    if align_orientation:
        acc_linear_phone = acc_filt - g_vec
        r_yaw = _yaw_rotation_matrix(yaw_offset_deg)
        r_total = r_yaw @ r_level

        acc_aligned = (r_total @ acc_linear_phone.T).T
        gyro_aligned = (r_total @ gyro_unbiased.T).T
    else:
        r_total = np.eye(3, dtype=float)
        acc_aligned = acc_filt - g_vec
        gyro_aligned = gyro_unbiased

    # 6. Build output table (carrying reference GNSS fields ONLY tagged as reference_*)
    out_df = pd.DataFrame(
        {
            "t_sec": np.round(t_sec, 6),
            "acc_raw_x": acc_raw[:, 0],
            "acc_raw_y": acc_raw[:, 1],
            "acc_raw_z": acc_raw[:, 2],
            "gyro_raw_x": gyro_raw[:, 0],
            "gyro_raw_y": gyro_raw[:, 1],
            "gyro_raw_z": gyro_raw[:, 2],
            "acc_filt_x": acc_filt[:, 0],
            "acc_filt_y": acc_filt[:, 1],
            "acc_filt_z": acc_filt[:, 2],
            "gyro_filt_x": gyro_unbiased[:, 0],
            "gyro_filt_y": gyro_unbiased[:, 1],
            "gyro_filt_z": gyro_unbiased[:, 2],
            "acc_aligned_x": acc_aligned[:, 0],
            "acc_aligned_y": acc_aligned[:, 1],
            "acc_aligned_z": acc_aligned[:, 2],
            "gyro_aligned_x": gyro_aligned[:, 0],
            "gyro_aligned_y": gyro_aligned[:, 1],
            "gyro_aligned_z": gyro_aligned[:, 2],
            "acc_vibration_rms": np.round(acc_vibration_rms, 5),
            "vibration_event": vibration_event.astype(int),
            "stationary_flag": stationary_mask.astype(int),
        }
    )
    if mag_raw is not None and compass_heading_deg is not None:
        out_df["mag_raw_x"] = mag_raw[:, 0]
        out_df["mag_raw_y"] = mag_raw[:, 1]
        out_df["mag_raw_z"] = mag_raw[:, 2]
        out_df["compass_heading_deg"] = np.round(compass_heading_deg, 3)

    trip_col = mapping.get("trip_id")
    if trip_col and trip_col in df.columns:
        out_df["trip_id"] = df[trip_col].astype(str)
    else:
        out_df["trip_id"] = str(dataset_cfg["options"].get("trip_id", Path(dataset_cfg["filename"]).stem))

    if mapping.get("gnss_lat") and mapping.get("gnss_lon"):
        out_df["ref_lat"] = pd.to_numeric(df[mapping["gnss_lat"]], errors="coerce")
        out_df["ref_lon"] = pd.to_numeric(df[mapping["gnss_lon"]], errors="coerce")
    if mapping.get("gnss_speed"):
        raw_speed = pd.to_numeric(df[mapping["gnss_speed"]], errors="coerce")
        out_df["ref_speed_ms"] = raw_speed / 3.6 if effective_speed_unit == "kmh" else raw_speed
    if mapping.get("gnss_heading"):
        out_df["ref_heading_deg"] = pd.to_numeric(df[mapping["gnss_heading"]], errors="coerce")
    if mapping.get("gnss_accuracy"):
        out_df["ref_gnss_accuracy_m"] = pd.to_numeric(df[mapping["gnss_accuracy"]], errors="coerce")

    meta = {
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_filename": dataset_cfg["filename"],
        "source_folder": dataset_cfg["source"],
        "row_count": int(len(out_df)),
        "duration_seconds": round(float(t_sec[-1] - t_sec[0]), 3),
        "sampling_rate_hz": round(float(fs), 3),
        "timestamp_diagnostics": timestamp_diag,
        "unit_diagnostics": unit_diag,
        "missing_interpolated_counts": missing_counts,
        "filter_options": {
            "method": filter_method,
            "acc_filter": acc_filter_info,
            "gyro_filter": gyro_filter_info,
        },
        "processing_options": {
            "yaw_alignment_mode": yaw_alignment_mode,
            "yaw_offset_deg": round(yaw_offset_deg, 2),
            "compass_calibration_duration_sec": compass_calibration_duration_sec,
            "compass_min_speed_ms": compass_min_speed_ms,
        },
        "noise_diagnostics": {
            "acc_vibration_noise_rms": round(acc_noise_rms, 5),
            "gyro_noise_rms": round(gyro_noise_rms, 5),
            "vibration_spike_count": vibration_spike_count,
            "vibration_event_count": int(np.sum(vibration_event)),
            "vibration_event_threshold_ms2": round(vibration_threshold, 5),
            "stationary_samples": stationary_count,
            "stationary_ratio_pct": round(100.0 * stationary_count / float(len(out_df)), 2),
            "gyro_bias_rad_s": [round(float(x), 6) for x in gyro_bias.tolist()],
        },
        "orientation_alignment": {
            "enabled": align_orientation,
            "gravity_mode": used_gravity_mode,
            "mean_gravity_phone": [round(float(x), 4) for x in mean_gravity_phone.tolist()],
            "detected_tilt_deg": round(tilt_deg, 2),
            "yaw_offset_deg": round(yaw_offset_deg, 2),
            "yaw_alignment_mode": yaw_alignment_mode,
            "yaw_calibration": yaw_calibration,
            "rotation_matrix": [[round(float(v), 5) for v in row] for row in r_total.tolist()],
        },
    }
    return out_df, meta


def preprocess_active_dataset(
    raw_dir: Path,
    uploads_dir: Path,
    processed_dir: Path,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Execute the Phase 3 IMU preprocessing pipeline on the active dataset and
    persist outputs to data/processed/preprocessed_imu.csv.
    """
    active_cfg = load_active_dataset_config(processed_dir)
    if not active_cfg:
        raise IMUPreprocessingError(
            "No active dataset is configured yet. Go to the Dataset page (Phase 2) and activate a file first."
        )

    try:
        file_path = resolve_dataset_path(
            active_cfg["source"], active_cfg["filename"], raw_dir, uploads_dir
        )
        df, _, _ = read_tabular_file(file_path)
    except DatasetValidationError as exc:
        raise IMUPreprocessingError(str(exc)) from exc

    out_df, meta = preprocess_dataframe_with_config(df, active_cfg, options=options)

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    csv_out = processed_dir / "preprocessed_imu.csv"
    out_df.to_csv(csv_out, index=False)

    meta["output_file"] = str(csv_out.name)
    (processed_dir / "preprocessed_imu_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


def load_preprocessed_summary_and_series(
    processed_dir: Path,
    max_points: int = 800,
) -> dict[str, Any]:
    """
    Load preprocessed IMU metadata and decimated time-series arrays for chart plotting.
    Never invents data if preprocessing has not been run yet.
    """
    processed_dir = Path(processed_dir)
    meta_path = processed_dir / "preprocessed_imu_meta.json"
    csv_path = processed_dir / "preprocessed_imu.csv"

    if not meta_path.is_file() or not csv_path.is_file():
        return {"ready": False, "meta": None, "series": None}

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chart_columns = {
        "t_sec",
        "acc_raw_x",
        "acc_raw_y",
        "acc_raw_z",
        "acc_aligned_x",
        "acc_aligned_y",
        "acc_aligned_z",
        "gyro_raw_x",
        "gyro_raw_y",
        "gyro_raw_z",
        "gyro_aligned_x",
        "gyro_aligned_y",
        "gyro_aligned_z",
        "stationary_flag",
    }
    df = pd.read_csv(csv_path, usecols=lambda column: column in chart_columns)

    # Evenly stride downsample ONLY for responsive browser charting
    step = max(1, len(df) // max_points)
    view_df = df.iloc[::step].reset_index(drop=True)

    series = {
        "total_points": int(len(df)),
        "plotted_points": int(len(view_df)),
        "downsample_step": int(step),
        "t_sec": view_df["t_sec"].round(3).tolist(),
        "acc_raw": {
            "x": view_df["acc_raw_x"].round(4).tolist(),
            "y": view_df["acc_raw_y"].round(4).tolist(),
            "z": view_df["acc_raw_z"].round(4).tolist(),
        },
        "acc_aligned": {
            "x": view_df["acc_aligned_x"].round(4).tolist(),
            "y": view_df["acc_aligned_y"].round(4).tolist(),
            "z": view_df["acc_aligned_z"].round(4).tolist(),
        },
        "gyro_raw": {
            "x": view_df["gyro_raw_x"].round(5).tolist(),
            "y": view_df["gyro_raw_y"].round(5).tolist(),
            "z": view_df["gyro_raw_z"].round(5).tolist(),
        },
        "gyro_aligned": {
            "x": view_df["gyro_aligned_x"].round(5).tolist(),
            "y": view_df["gyro_aligned_y"].round(5).tolist(),
            "z": view_df["gyro_aligned_z"].round(5).tolist(),
        },
        "stationary_flag": view_df["stationary_flag"].astype(int).tolist(),
    }

    return {"ready": True, "meta": meta, "series": series}
