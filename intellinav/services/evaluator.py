"""
Ground-Truth Performance Analysis & Outage Benchmarking Service (Phase 8).

Scientific rules enforced here:
1. Never invents or extrapolates accuracy numbers. Every metric is computed directly
   from saved Phase 3–7 pipeline outputs against dataset reference ground truth.
2. Clearly separates held-out trip ML speed model metrics (Phase 4) from simulated
   GNSS outage trajectory benchmarks (Phases 5–7).
3. Supports an optional multi-duration outage sensitivity sweep (e.g. 10s, 20s, 30s, 60s)
   executed in an isolated temporary directory so the user's saved Phase 5–7 files
   are never overwritten.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from intellinav.services.dead_reckoning import DeadReckoningError, run_dead_reckoning
from intellinav.services.sensor_fusion import SensorFusionError, run_ekf_fusion


class EvaluationError(ValueError):
    """Raised when evaluation prerequisites or benchmark parameters are invalid."""


def _load_json(path: Path) -> dict[str, Any] | None:
    """Safely load a JSON file if it exists and is valid JSON."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _compute_error_stats(err_arr: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Compute RMSE, MAE, P95, Max, and End error on finite samples within mask."""
    idx = np.where(mask & np.isfinite(err_arr))[0]
    if idx.size == 0:
        return {
            "sample_count": 0,
            "rmse_m": None,
            "mae_m": None,
            "p95_m": None,
            "max_m": None,
            "end_error_m": None,
        }
    vals = err_arr[idx]
    return {
        "sample_count": int(vals.size),
        "rmse_m": round(float(np.sqrt(np.mean(vals**2))), 3),
        "mae_m": round(float(np.mean(vals)), 3),
        "p95_m": round(float(np.percentile(vals, 95)), 3),
        "max_m": round(float(np.max(vals)), 3),
        "end_error_m": round(float(vals[-1]), 3),
    }


def _pct_improvement(baseline: float | None, candidate: float | None) -> float | None:
    """Return percentage error reduction from baseline to candidate, or None."""
    if baseline is None or candidate is None or baseline <= 1e-9:
        return None
    return round(100.0 * (baseline - candidate) / baseline, 2)


def _run_outage_duration_sweep(
    processed_dir: Path,
    durations_sec: list[float],
    ekf_parameters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Execute real Phase 5 Dead Reckoning + Phase 6 EKF Fusion across multiple outage
    durations in an isolated temporary directory without modifying saved user results.
    """
    imu_csv = processed_dir / "preprocessed_imu.csv"
    pred_csv = processed_dir / "predicted_speed.csv"
    dr_meta = _load_json(processed_dir / "dead_reckoning_meta.json")

    if not imu_csv.is_file() or not pred_csv.is_file() or not dr_meta:
        raise EvaluationError(
            "Multi-duration outage sweep requires Phases 3, 4, and 5 outputs on disk."
        )

    imu_df = pd.read_csv(imu_csv, usecols=["t_sec"])
    t_min = float(imu_df["t_sec"].iloc[0])
    t_max = float(imu_df["t_sec"].iloc[-1])
    trip_duration = t_max - t_min
    if trip_duration <= 2.0:
        raise EvaluationError("Active trip duration is too short for an outage duration sweep.")

    gyro_yaw_sign = int(dr_meta.get("gyro_yaw_sign", 1))
    apply_zupt = bool(dr_meta.get("apply_zupt", True))
    has_ref = bool(dr_meta.get("has_reference_coordinates"))

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp_dir = Path(tmp_name)
        shutil.copy2(imu_csv, tmp_dir / "preprocessed_imu.csv")
        shutil.copy2(pred_csv, tmp_dir / "predicted_speed.csv")

        for dur in durations_sec:
            if not math.isfinite(dur) or dur < 2.0:
                raise EvaluationError(
                    f"Outage duration '{dur}' s must be a finite number >= 2.0 s."
                )

            # Anchor outage start at 15% into the trip (leaving pre-outage GNSS & post-recovery margin)
            out_start = round(t_min + 0.15 * trip_duration, 2)
            out_end = round(out_start + dur, 2)
            if out_end >= t_max - 0.5:
                # Shift earlier if trip is compact while preserving >= 1.0 s pre-outage & >= 0.5 s recovery
                out_start = round(max(t_min + 1.0, t_max - 0.5 - dur), 2)
                out_end = round(out_start + dur, 2)

            if out_start <= t_min or out_end >= t_max or out_end <= out_start:
                results.append(
                    {
                        "duration_sec": round(dur, 1),
                        "status": "skipped",
                        "reason": f"Trip duration ({trip_duration:.1f} s) too short for {dur:.1f} s outage + recovery.",
                    }
                )
                continue

            try:
                dr_res = run_dead_reckoning(
                    tmp_dir,
                    options={
                        "outage_start_sec": out_start,
                        "outage_end_sec": out_end,
                        "gyro_yaw_sign": gyro_yaw_sign,
                        "apply_zupt": apply_zupt,
                    },
                )
                ekf_res = None
                if has_ref:
                    ekf_res = run_ekf_fusion(tmp_dir, options=ekf_parameters or {})
            except (DeadReckoningError, SensorFusionError) as exc:
                results.append(
                    {
                        "duration_sec": round(dur, 1),
                        "status": "skipped",
                        "reason": str(exc),
                    }
                )
                continue

            om = dr_res.get("outage_metrics") or {}
            ekf_metrics = (ekf_res or {}).get("metrics") or {}
            results.append(
                {
                    "duration_sec": round(dur, 1),
                    "status": "measured",
                    "outage_start_sec": out_start,
                    "outage_end_sec": out_end,
                    "dr_outage_distance_m": dr_res.get("dr_outage_distance_m"),
                    "dr_outage_rmse_m": om.get("outage_ate_rmse_m"),
                    "dr_outage_end_error_m": om.get("outage_end_error_m"),
                    "dr_drift_pct_of_distance": om.get("drift_pct_of_distance"),
                    "ekf_outage_rmse_m": (ekf_metrics.get("outage_window") or {}).get("ekf", {}).get("rmse_m"),
                    "ekf_post_recovery_rmse_m": (ekf_metrics.get("post_recovery") or {}).get("ekf", {}).get("rmse_m"),
                    "ekf_peak_uncertainty_std_m": (ekf_res or {}).get("peak_uncertainty_std_m"),
                }
            )

    return results


def compute_performance_report(
    processed_dir: Path,
    models_dir: Path,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Aggregate measured ground-truth benchmarks across Phases 3–7 and optionally
    execute a multi-duration outage stress sweep.
    """
    processed_dir = Path(processed_dir)
    models_dir = Path(models_dir)

    imu_meta = _load_json(processed_dir / "preprocessed_imu_meta.json")
    speed_model_meta = _load_json(models_dir / "speed_model_meta.json")
    active_speed_meta = _load_json(processed_dir / "predicted_speed_meta.json")
    dr_meta = _load_json(processed_dir / "dead_reckoning_meta.json")
    ekf_meta = _load_json(processed_dir / "ekf_fusion_meta.json")
    mm_meta = _load_json(processed_dir / "map_matching_meta.json")

    if not speed_model_meta and not dr_meta:
        raise EvaluationError(
            "No evaluation results found. Train/evaluate the Phase 4 Speed Model or run Phase 5 Dead Reckoning first."
        )

    opts = options or {}
    run_sweep = bool(opts.get("run_outage_sweep", False))
    raw_durations = opts.get("durations_sec", [10.0, 20.0, 30.0, 60.0])
    if not isinstance(raw_durations, list) or len(raw_durations) == 0:
        raise EvaluationError("durations_sec must be a non-empty list of outage durations in seconds.")
    try:
        durations_sec = [float(d) for d in raw_durations]
    except (TypeError, ValueError) as exc:
        raise EvaluationError("All durations_sec entries must be numeric.") from exc

    # Build unified trajectory error comparison from saved CSVs when available
    trajectory_segments: dict[str, dict[str, Any]] | None = None
    trajectory_series: dict[str, Any] | None = None
    outage_window_info: dict[str, Any] | None = None

    dr_csv = processed_dir / "dead_reckoning.csv"
    ekf_csv = processed_dir / "ekf_fusion.csv"
    mm_csv = processed_dir / "map_matched.csv"

    if dr_meta and dr_csv.is_file():
        dr_df = pd.read_csv(dr_csv)
        t_sec = dr_df["t_sec"].to_numpy(dtype=float)
        gnss_avail = dr_df["gnss_available"].to_numpy(dtype=int) == 1
        outage_mask = ~gnss_avail
        n = len(t_sec)
        out_idx = np.where(outage_mask)[0]
        if out_idx.size > 0:
            pre_mask = np.arange(n) < int(out_idx[0])
            post_mask = np.arange(n) > int(out_idx[-1])
        else:
            pre_mask = np.zeros(n, dtype=bool)
            post_mask = np.zeros(n, dtype=bool)
        full_mask = np.ones(n, dtype=bool)

        outage_window_info = {
            "outage_start_sec": dr_meta.get("outage_start_sec"),
            "outage_end_sec": dr_meta.get("outage_end_sec"),
            "outage_duration_sec": dr_meta.get("outage_duration_sec"),
            "has_reference_coordinates": bool(dr_meta.get("has_reference_coordinates")),
        }

        if dr_meta.get("has_reference_coordinates") and "pos_error_m" in dr_df.columns:
            dr_err = pd.to_numeric(dr_df["pos_error_m"], errors="coerce").to_numpy(dtype=float)

            ekf_err = None
            if ekf_meta and ekf_csv.is_file():
                ekf_df = pd.read_csv(ekf_csv)
                if len(ekf_df) == n and "ekf_error_m" in ekf_df.columns:
                    ekf_err = pd.to_numeric(ekf_df["ekf_error_m"], errors="coerce").to_numpy(dtype=float)

            mm_err = None
            if mm_meta and mm_csv.is_file():
                mm_df = pd.read_csv(mm_csv)
                if len(mm_df) == n and "mm_error_m" in mm_df.columns:
                    mm_err = pd.to_numeric(mm_df["mm_error_m"], errors="coerce").to_numpy(dtype=float)

            segment_masks = {
                "pre_outage": pre_mask,
                "outage_window": outage_mask,
                "post_recovery": post_mask,
                "full_trip": full_mask,
            }
            trajectory_segments = {}
            for seg_name, mask in segment_masks.items():
                trajectory_segments[seg_name] = {
                    "dead_reckoning": _compute_error_stats(dr_err, mask),
                    "ekf": _compute_error_stats(ekf_err, mask) if ekf_err is not None else None,
                    "map_matched": _compute_error_stats(mm_err, mask) if mm_err is not None else None,
                }

            step = max(1, n // 800)
            sl = slice(None, None, step)
            trajectory_series = {
                "t_sec": [round(float(x), 2) for x in t_sec[sl]],
                "gnss_available": gnss_avail.astype(int)[sl].tolist(),
                "dr_error_m": [None if np.isnan(x) else round(float(x), 3) for x in dr_err[sl]],
                "ekf_error_m": (
                    [None if np.isnan(x) else round(float(x), 3) for x in ekf_err[sl]]
                    if ekf_err is not None
                    else None
                ),
                "mm_error_m": (
                    [None if np.isnan(x) else round(float(x), 3) for x in mm_err[sl]]
                    if mm_err is not None
                    else None
                ),
            }

    # Improvement summary
    improvements: dict[str, float | None] = {
        "ekf_vs_dr_full_rmse_reduction_pct": None,
        "ekf_vs_dr_recovery_rmse_reduction_pct": None,
        "mm_vs_dr_outage_rmse_reduction_pct": None,
        "mm_vs_ekf_full_rmse_reduction_pct": None,
    }
    if trajectory_segments:
        full_seg = trajectory_segments["full_trip"]
        out_seg = trajectory_segments["outage_window"]
        post_seg = trajectory_segments["post_recovery"]

        dr_full_rmse = full_seg["dead_reckoning"]["rmse_m"]
        ekf_full_rmse = (full_seg["ekf"] or {}).get("rmse_m")
        mm_full_rmse = (full_seg["map_matched"] or {}).get("rmse_m")
        dr_out_rmse = out_seg["dead_reckoning"]["rmse_m"]
        mm_out_rmse = (out_seg["map_matched"] or {}).get("rmse_m")
        dr_post_rmse = post_seg["dead_reckoning"]["rmse_m"]
        ekf_post_rmse = (post_seg["ekf"] or {}).get("rmse_m")

        improvements = {
            "ekf_vs_dr_full_rmse_reduction_pct": _pct_improvement(dr_full_rmse, ekf_full_rmse),
            "ekf_vs_dr_recovery_rmse_reduction_pct": _pct_improvement(dr_post_rmse, ekf_post_rmse),
            "mm_vs_dr_outage_rmse_reduction_pct": _pct_improvement(dr_out_rmse, mm_out_rmse),
            "mm_vs_ekf_full_rmse_reduction_pct": _pct_improvement(ekf_full_rmse, mm_full_rmse),
        }

    outage_sweep = None
    if run_sweep:
        ekf_params = (ekf_meta or {}).get("parameters")
        outage_sweep = _run_outage_duration_sweep(
            processed_dir=processed_dir,
            durations_sec=durations_sec,
            ekf_parameters=ekf_params,
        )

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_transparency": {
            "speed_evaluation_mode": "held_out_trip_split" if speed_model_meta else None,
            "trajectory_evaluation_mode": "simulated_gnss_outage_vs_reference_gnss" if dr_meta else None,
            "no_fabricated_metrics": True,
        },
        "imu_preprocessing": (
            {
                "filter_method": (imu_meta.get("filter_options") or {}).get("method"),
                "sampling_rate_hz": imu_meta.get("sampling_rate_hz"),
                "acc_noise_rms_ms2": (imu_meta.get("noise_diagnostics") or {}).get("acc_vibration_noise_rms"),
                "gyro_noise_rms_rads": (imu_meta.get("noise_diagnostics") or {}).get("gyro_noise_rms"),
                "gravity_alignment_mode": (imu_meta.get("orientation_alignment") or {}).get("gravity_mode"),
            }
            if imu_meta
            else None
        ),
        "speed_model": (
            {
                "model_type": speed_model_meta.get("model_type"),
                "model_label": speed_model_meta.get("model_label"),
                "train_trips": speed_model_meta.get("train_trips"),
                "test_trips": speed_model_meta.get("test_trips"),
                "test_metrics": speed_model_meta.get("test_metrics"),
                "active_trip_eval": (active_speed_meta or {}).get("evaluation_vs_reference"),
                "trained_on_active_trip": (active_speed_meta or {}).get("trained_on_this_trip"),
            }
            if speed_model_meta
            else None
        ),
        "outage_window": outage_window_info,
        "trajectory_segments": trajectory_segments,
        "improvements": improvements,
        "map_matching_summary": (
            {
                "source_trajectory": mm_meta.get("source_trajectory"),
                "snap_rate_pct": mm_meta.get("snap_rate_pct"),
                "mean_snap_distance_m": mm_meta.get("mean_snap_distance_m"),
                "osm_way_count": mm_meta.get("osm_way_count"),
            }
            if mm_meta
            else None
        ),
        "outage_sweep": outage_sweep,
        "series": trajectory_series,
    }

    (processed_dir / "performance_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def export_performance_csv(report: dict[str, Any]) -> str:
    """Serialize benchmark segment metrics and optional outage sweep into a clean CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["section", "segment_or_duration", "method", "sample_count", "rmse", "mae", "p95", "max", "end_error"])

    sm = report.get("speed_model")
    if sm and sm.get("test_metrics"):
        tm = sm["test_metrics"]
        writer.writerow([
            "held_out_speed_model",
            "test_trips",
            sm.get("model_type"),
            "",
            tm.get("rmse_ms"),
            tm.get("mae_ms"),
            "",
            tm.get("max_error_ms"),
            "",
        ])

    segs = report.get("trajectory_segments") or {}
    for seg_name in ("pre_outage", "outage_window", "post_recovery", "full_trip"):
        seg_data = segs.get(seg_name) or {}
        for method in ("dead_reckoning", "ekf", "map_matched"):
            stats = seg_data.get(method)
            if not stats:
                continue
            writer.writerow([
                "trajectory_benchmark_m",
                seg_name,
                method,
                stats.get("sample_count"),
                stats.get("rmse_m"),
                stats.get("mae_m"),
                stats.get("p95_m"),
                stats.get("max_m"),
                stats.get("end_error_m"),
            ])

    for row in report.get("outage_sweep") or []:
        if row.get("status") != "measured":
            continue
        writer.writerow([
            "outage_duration_sweep",
            f"{row.get('duration_sec')}s",
            "dead_reckoning",
            "",
            row.get("dr_outage_rmse_m"),
            "",
            "",
            "",
            row.get("dr_outage_end_error_m"),
        ])
        if row.get("ekf_outage_rmse_m") is not None:
            writer.writerow([
                "outage_duration_sweep",
                f"{row.get('duration_sec')}s",
                "ekf",
                "",
                row.get("ekf_outage_rmse_m"),
                "",
                "",
                "",
                row.get("ekf_post_recovery_rmse_m"),
            ])

    return buf.getvalue()


def load_performance_status(processed_dir: Path, models_dir: Path) -> dict[str, Any]:
    """Return upstream pipeline readiness flags and saved performance report if available."""
    processed_dir = Path(processed_dir)
    models_dir = Path(models_dir)

    dr_meta = _load_json(processed_dir / "dead_reckoning_meta.json")
    stages = {
        "imu_ready": (processed_dir / "preprocessed_imu_meta.json").is_file(),
        "speed_model_ready": (models_dir / "speed_model_meta.json").is_file(),
        "active_speed_ready": (processed_dir / "predicted_speed_meta.json").is_file(),
        "dr_ready": dr_meta is not None and (processed_dir / "dead_reckoning.csv").is_file(),
        "ekf_ready": (processed_dir / "ekf_fusion_meta.json").is_file(),
        "mm_ready": (processed_dir / "map_matching_meta.json").is_file(),
        "has_gnss_coordinates": bool(dr_meta and dr_meta.get("has_reference_coordinates")),
    }
    report = _load_json(processed_dir / "performance_report.json")
    return {
        "ready": report is not None,
        "can_evaluate": bool(stages["speed_model_ready"] or stages["dr_ready"]),
        "stages": stages,
        "report": report,
    }
