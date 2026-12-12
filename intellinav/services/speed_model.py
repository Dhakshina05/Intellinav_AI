"""
AI-Based Speed Prediction Service (Phase 4).

Scientific rules enforced here:
1. Only smartphone IMU features available during a GNSS outage are used as model inputs.
   GNSS/reference columns (ref_speed_ms, ref_lat, ref_lon, ref_heading_deg) are NEVER
   included in feature matrices.
2. Reference speed (ref_speed_ms) is used strictly as the training target (y) and
   held-out evaluation ground truth.
3. Training and testing are strictly split by separate trips/drives (zero overlap)
   to prevent temporal data leakage.
4. Trained Scikit-learn pipelines are persisted with Joblib in models/.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from intellinav.services.dataset_loader import (
    DatasetValidationError,
    read_tabular_file,
    resolve_dataset_path,
)
from intellinav.services.imu_preprocessor import (
    IMUPreprocessingError,
    preprocess_dataframe_with_config,
)


class SpeedModelError(ValueError):
    """Raised when speed model training, validation, or inference fails."""


SUPPORTED_MODELS: dict[str, str] = {
    "random_forest": "Random Forest Regressor (Scikit-learn)",
    "hist_gradient_boosting": "Histogram Gradient Boosting Regressor (Scikit-learn)",
    "extra_trees": "Extra Trees Regressor (Scikit-learn)",
    "ridge": "Ridge Linear Regression + StandardScaler (Baseline)",
}


def _build_regressor(model_type: str):
    """Instantiate a Scikit-learn regressor pipeline with deterministic random state."""
    if model_type == "random_forest":
        reg = RandomForestRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
        )
    elif model_type == "hist_gradient_boosting":
        reg = HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            random_state=42,
        )
    elif model_type == "extra_trees":
        reg = ExtraTreesRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
        )
    elif model_type == "ridge":
        reg = Ridge(alpha=1.0)
    else:
        raise SpeedModelError(
            f"Unsupported model_type '{model_type}'. Choose one of: {', '.join(sorted(SUPPORTED_MODELS.keys()))}."
        )

    return Pipeline([("scaler", StandardScaler()), ("regressor", reg)])


def extract_imu_window_features(
    imu_df: pd.DataFrame,
    sampling_rate_hz: float,
    window_sec: float = 2.0,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Build strictly causal, IMU-only sliding-window features from preprocessed IMU data.

    Never accesses any GNSS or reference columns.
    """
    required_cols = [
        "acc_aligned_x",
        "acc_aligned_y",
        "acc_aligned_z",
        "gyro_aligned_x",
        "gyro_aligned_y",
        "gyro_aligned_z",
        "stationary_flag",
    ]
    missing = [c for c in required_cols if c not in imu_df.columns]
    if missing:
        raise SpeedModelError(
            f"Preprocessed IMU DataFrame is missing required columns: {', '.join(missing)}"
        )

    fs = max(1.0, float(sampling_rate_hz))
    win_long = max(5, int(round(float(window_sec) * fs)))
    win_short = max(3, int(round(0.5 * float(window_sec) * fs)))

    ax = imu_df["acc_aligned_x"].astype(float)
    ay = imu_df["acc_aligned_y"].astype(float)
    az = imu_df["acc_aligned_z"].astype(float)
    gx = imu_df["gyro_aligned_x"].astype(float)
    gy = imu_df["gyro_aligned_y"].astype(float)
    gz = imu_df["gyro_aligned_z"].astype(float)
    zupt = imu_df["stationary_flag"].astype(float)

    acc_horiz = np.sqrt(ax**2 + ay**2)
    acc_total = np.sqrt(ax**2 + ay**2 + az**2)
    gyro_total = np.sqrt(gx**2 + gy**2 + gz**2)
    abs_gz = gz.abs()
    vibration_rms = (
        pd.to_numeric(imu_df["acc_vibration_rms"], errors="coerce").fillna(0.0)
        if "acc_vibration_rms" in imu_df.columns
        else pd.Series(0.0, index=imu_df.index)
    )
    vibration_event = (
        pd.to_numeric(imu_df["vibration_event"], errors="coerce").fillna(0.0)
        if "vibration_event" in imu_df.columns
        else pd.Series(0.0, index=imu_df.index)
    )

    # Instantaneous causal jerk magnitude
    jerk_horiz = acc_horiz.diff().fillna(0.0) * fs

    def _rms(series: pd.Series, w: int) -> pd.Series:
        return np.sqrt((series**2).rolling(w, min_periods=1).mean())

    features = pd.DataFrame(
        {
            # Instantaneous aligned IMU signals
            "acc_x": ax,
            "acc_y": ay,
            "acc_z": az,
            "acc_horiz_mag": acc_horiz,
            "acc_total_mag": acc_total,
            "gyro_x": gx,
            "gyro_y": gy,
            "gyro_z": gz,
            "gyro_total_mag": gyro_total,
            "stationary_flag": zupt,
            # Short causal window statistics
            "acc_horiz_mean_short": acc_horiz.rolling(win_short, min_periods=1).mean(),
            "acc_horiz_std_short": acc_horiz.rolling(win_short, min_periods=1).std().fillna(0.0),
            "acc_horiz_rms_short": _rms(acc_horiz, win_short),
            "gyro_total_rms_short": _rms(gyro_total, win_short),
            "vibration_rms_mean_short": vibration_rms.rolling(win_short, min_periods=1).mean(),
            "vibration_event_ratio_short": vibration_event.rolling(win_short, min_periods=1).mean(),
            # Primary causal window statistics
            "acc_x_mean": ax.rolling(win_long, min_periods=1).mean(),
            "acc_x_std": ax.rolling(win_long, min_periods=1).std().fillna(0.0),
            "acc_y_mean": ay.rolling(win_long, min_periods=1).mean(),
            "acc_y_std": ay.rolling(win_long, min_periods=1).std().fillna(0.0),
            "acc_z_std": az.rolling(win_long, min_periods=1).std().fillna(0.0),
            "acc_horiz_mean": acc_horiz.rolling(win_long, min_periods=1).mean(),
            "acc_horiz_std": acc_horiz.rolling(win_long, min_periods=1).std().fillna(0.0),
            "acc_horiz_max": acc_horiz.rolling(win_long, min_periods=1).max(),
            "acc_horiz_rms": _rms(acc_horiz, win_long),
            "acc_total_rms": _rms(acc_total, win_long),
            "jerk_horiz_rms": _rms(jerk_horiz, win_long),
            "gyro_x_std": gx.rolling(win_long, min_periods=1).std().fillna(0.0),
            "gyro_y_std": gy.rolling(win_long, min_periods=1).std().fillna(0.0),
            "gyro_z_mean": gz.rolling(win_long, min_periods=1).mean(),
            "gyro_z_std": gz.rolling(win_long, min_periods=1).std().fillna(0.0),
            "gyro_z_abs_mean": abs_gz.rolling(win_long, min_periods=1).mean(),
            "gyro_total_rms": _rms(gyro_total, win_long),
            "stationary_ratio": zupt.rolling(win_long, min_periods=1).mean(),
        }
    )
    features = features.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return features, list(features.columns)


def list_configured_trips(processed_dir: Path) -> list[dict[str, Any]]:
    """
    Scan data/processed/configs/*.json and enumerate every configured trip.

    If a single configured file contains multiple trip_id values, each trip is
    listed separately so train/test splitting remains strictly leak-free.
    """
    configs_dir = Path(processed_dir) / "configs"
    if not configs_dir.is_dir():
        return []

    trips: list[dict[str, Any]] = []
    for cfg_path in sorted(configs_dir.glob("*.json"), key=lambda p: p.name.lower()):
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        has_ref_speed = bool(cfg.get("capabilities", {}).get("has_reference_speed"))
        detected_trips = cfg.get("trips_detected") or [cfg.get("options", {}).get("trip_id", cfg["filename"])]
        for trip_id in detected_trips:
            trip_key = f"{cfg['source']}::{cfg['filename']}::{trip_id}"
            trips.append(
                {
                    "trip_key": trip_key,
                    "trip_id": str(trip_id),
                    "source": cfg["source"],
                    "filename": cfg["filename"],
                    "config_file": cfg_path.name,
                    "row_count": cfg.get("row_count"),
                    "estimated_hz": cfg.get("timing", {}).get("estimated_hz"),
                    "duration_seconds": cfg.get("timing", {}).get("duration_seconds"),
                    "has_reference_speed": has_ref_speed,
                }
            )
    return trips


def _load_and_preprocess_trip(
    trip_meta: dict[str, Any],
    raw_dir: Path,
    uploads_dir: Path,
    processed_dir: Path,
    preprocess_options: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, float]:
    """Load a single trip config, isolate its rows if multi-trip, and run Phase 3 IMU preprocessing."""
    cfg_path = Path(processed_dir) / "configs" / trip_meta["config_file"]
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    file_path = resolve_dataset_path(cfg["source"], cfg["filename"], raw_dir, uploads_dir)
    raw_df, _, _ = read_tabular_file(file_path)

    trip_col = cfg["mapping"].get("trip_id")
    if trip_col and trip_col in raw_df.columns:
        raw_df = raw_df[raw_df[trip_col].astype(str) == str(trip_meta["trip_id"])].reset_index(drop=True)
        if len(raw_df) < 6:
            raise SpeedModelError(
                f"Trip '{trip_meta['trip_id']}' in '{cfg['filename']}' has too few rows ({len(raw_df)})."
            )

    imu_df, imu_meta = preprocess_dataframe_with_config(raw_df, cfg, options=preprocess_options)
    if "ref_speed_ms" not in imu_df.columns or imu_df["ref_speed_ms"].isna().all():
        raise SpeedModelError(
            f"Trip '{trip_meta['filename']}' does not have a mapped Reference Speed column."
        )

    return imu_df, float(imu_meta["sampling_rate_hz"])


def _compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_mean: float,
) -> dict[str, float]:
    """Compute real regression metrics in m/s and km/h plus naive mean-baseline RMSE."""
    rmse_ms = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae_ms = float(mean_absolute_error(y_true, y_pred))
    max_err_ms = float(np.max(np.abs(y_true - y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 and np.std(y_true) > 1e-9 else 0.0

    baseline_preds = np.full_like(y_true, fill_value=train_mean, dtype=float)
    baseline_rmse_ms = float(np.sqrt(mean_squared_error(y_true, baseline_preds)))

    return {
        "rmse_ms": round(rmse_ms, 4),
        "mae_ms": round(mae_ms, 4),
        "max_error_ms": round(max_err_ms, 4),
        "r2_score": round(r2, 4),
        "rmse_kmh": round(rmse_ms * 3.6, 3),
        "mae_kmh": round(mae_ms * 3.6, 3),
        "baseline_mean_rmse_ms": round(baseline_rmse_ms, 4),
    }


def _predict_speed_with_uncertainty(
    pipeline: Pipeline,
    features: pd.DataFrame,
    fallback_std_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return non-negative speed predictions and a model-dispersion estimate in m/s."""
    predictions = np.asarray(pipeline.predict(features), dtype=float)
    regressor = pipeline.named_steps["regressor"]
    estimators = getattr(regressor, "estimators_", None)
    if estimators is not None and len(estimators) > 1:
        scaled_features = pipeline.named_steps["scaler"].transform(features)
        member_predictions = np.vstack(
            [estimator.predict(scaled_features) for estimator in estimators]
        )
        uncertainty = np.std(member_predictions, axis=0, ddof=1)
    else:
        uncertainty = np.full(len(features), fallback_std_ms, dtype=float)
    uncertainty = np.maximum(np.nan_to_num(uncertainty, nan=fallback_std_ms), 0.0)
    return np.clip(predictions, 0.0, None), uncertainty


def train_and_evaluate_speed_model(
    raw_dir: Path,
    uploads_dir: Path,
    processed_dir: Path,
    models_dir: Path,
    train_trip_keys: list[str],
    test_trip_keys: list[str],
    model_type: str = "random_forest",
    window_sec: float = 2.0,
    preprocess_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Train a Scikit-learn speed predictor on selected training trips and evaluate
    strictly on separate held-out testing trips.
    """
    if not train_trip_keys or not test_trip_keys:
        raise SpeedModelError(
            "Both 'train_trips' and 'test_trips' must include at least one separate trip."
        )

    overlap = set(train_trip_keys) & set(test_trip_keys)
    if overlap:
        raise SpeedModelError(
            "Data leakage prevented: training and testing trips must be completely separate. "
            f"Overlapping trip(s): {', '.join(sorted(overlap))}"
        )

    if not (0.3 <= float(window_sec) <= 10.0):
        raise SpeedModelError("Sliding window duration (window_sec) must be between 0.3 and 10.0 seconds.")

    available = {t["trip_key"]: t for t in list_configured_trips(processed_dir)}
    if len(available) < 2:
        raise SpeedModelError(
            "At least 2 separate configured trips are required for leakage-free trip-level splitting. "
            "Configure another trip in the Dataset page first."
        )

    for key in train_trip_keys + test_trip_keys:
        if key not in available:
            raise SpeedModelError(f"Selected trip '{key}' was not found in configured datasets.")
        if not available[key]["has_reference_speed"]:
            raise SpeedModelError(
                f"Trip '{available[key]['filename']}' has no Reference Speed mapped (required for training/evaluation)."
            )

    def _assemble_split(keys: list[str]) -> tuple[pd.DataFrame, np.ndarray, pd.Series, pd.Series]:
        x_parts, y_parts, t_parts, trip_parts = [], [], [], []
        for k in keys:
            try:
                imu_df, fs = _load_and_preprocess_trip(
                    available[k], raw_dir, uploads_dir, processed_dir, preprocess_options
                )
            except (DatasetValidationError, IMUPreprocessingError) as exc:
                raise SpeedModelError(str(exc)) from exc

            valid_y = imu_df["ref_speed_ms"].notna() & (imu_df["ref_speed_ms"] >= 0)
            feat_df, _ = extract_imu_window_features(imu_df, fs, window_sec=float(window_sec))
            feat_df = feat_df.loc[valid_y].reset_index(drop=True)
            y_vals = imu_df.loc[valid_y, "ref_speed_ms"].to_numpy(dtype=float)
            t_vals = imu_df.loc[valid_y, "t_sec"].reset_index(drop=True)
            trip_vals = pd.Series([available[k]["trip_id"]] * len(y_vals))

            if len(y_vals) < 5:
                raise SpeedModelError(
                    f"Trip '{available[k]['trip_id']}' has fewer than 5 valid reference speed rows."
                )
            x_parts.append(feat_df)
            y_parts.append(y_vals)
            t_parts.append(t_vals)
            trip_parts.append(trip_vals)

        return (
            pd.concat(x_parts, ignore_index=True),
            np.concatenate(y_parts),
            pd.concat(t_parts, ignore_index=True),
            pd.concat(trip_parts, ignore_index=True),
        )

    x_train, y_train, _, _ = _assemble_split(train_trip_keys)
    x_test, y_test, t_test, trip_test = _assemble_split(test_trip_keys)
    feature_names = list(x_train.columns)

    pipeline = _build_regressor(model_type)
    pipeline.fit(x_train, y_train)

    raw_train_predictions = np.asarray(pipeline.predict(x_train), dtype=float)
    training_residual_std_ms = float(
        np.sqrt(mean_squared_error(y_train, raw_train_predictions))
    )
    y_pred_train, _ = _predict_speed_with_uncertainty(
        pipeline, x_train, training_residual_std_ms
    )
    y_pred_test, y_pred_test_std = _predict_speed_with_uncertainty(
        pipeline, x_test, training_residual_std_ms
    )

    train_mean = float(np.mean(y_train))
    test_metrics = _compute_regression_metrics(y_test, y_pred_test, train_mean)
    train_metrics = _compute_regression_metrics(y_train, y_pred_train, train_mean)

    # Optional feature importance for tree models
    regressor = pipeline.named_steps["regressor"]
    top_features: list[dict[str, Any]] = []
    if hasattr(regressor, "feature_importances_"):
        importances = regressor.feature_importances_
        order = np.argsort(importances)[::-1][:8]
        top_features = [
            {"feature": feature_names[idx], "importance": round(float(importances[idx]), 4)}
            for idx in order
        ]

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": model_type,
        "model_label": SUPPORTED_MODELS[model_type],
        "window_sec": float(window_sec),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "train_trips": [available[k]["trip_id"] for k in train_trip_keys],
        "test_trips": [available[k]["trip_id"] for k in test_trip_keys],
        "train_trip_keys": train_trip_keys,
        "test_trip_keys": test_trip_keys,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "training_residual_std_ms": round(training_residual_std_ms, 4),
        "speed_uncertainty_method": (
            "per-tree prediction standard deviation (uncalibrated)"
            if hasattr(pipeline.named_steps["regressor"], "estimators_")
            else "training residual RMSE (uncalibrated)"
        ),
        "preprocess_options": {
            "yaw_alignment_mode": str((preprocess_options or {}).get("yaw_alignment_mode", "manual")),
            "compass_calibration_duration_sec": float(
                (preprocess_options or {}).get("compass_calibration_duration_sec", 10.0)
            ),
            "compass_min_speed_ms": float(
                (preprocess_options or {}).get("compass_min_speed_ms", 3.0)
            ),
        },
        "test_metrics": test_metrics,
        "train_metrics": train_metrics,
        "top_features": top_features,
        "model_file": "speed_model.joblib",
    }

    bundle = {
        "pipeline": pipeline,
        "feature_names": feature_names,
        "window_sec": float(window_sec),
        "model_type": model_type,
        "meta": meta,
    }
    joblib.dump(bundle, models_dir / "speed_model.joblib")
    (models_dir / "speed_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Save held-out test predictions for chart visualization
    test_pred_df = pd.DataFrame(
        {
            "sample_idx": np.arange(len(y_test)),
            "trip_id": trip_test,
            "t_sec": t_test,
            "ref_speed_ms": np.round(y_test, 4),
            "pred_speed_ms": np.round(y_pred_test, 4),
            "pred_speed_std_ms": np.round(y_pred_test_std, 4),
        }
    )
    test_pred_df.to_csv(processed_dir / "speed_test_predictions.csv", index=False)

    return meta


def predict_speed_for_active_trip(
    processed_dir: Path,
    models_dir: Path,
) -> dict[str, Any]:
    """
    Run IMU-only speed inference on the active preprocessed IMU dataset using
    the saved Joblib model. Never feeds GNSS columns into the model.
    """
    processed_dir = Path(processed_dir)
    models_dir = Path(models_dir)
    model_path = models_dir / "speed_model.joblib"
    imu_csv = processed_dir / "preprocessed_imu.csv"
    imu_meta_path = processed_dir / "preprocessed_imu_meta.json"

    if not model_path.is_file():
        raise SpeedModelError("No trained speed model found in models/. Train a model first.")
    if not imu_csv.is_file() or not imu_meta_path.is_file():
        raise SpeedModelError(
            "No preprocessed IMU stream found. Run Phase 3 IMU Preprocessing first."
        )

    bundle = joblib.load(model_path)
    imu_df = pd.read_csv(imu_csv)
    imu_meta = json.loads(imu_meta_path.read_text(encoding="utf-8"))
    trained_preprocess = bundle.get("meta", {}).get("preprocess_options")
    active_preprocess = imu_meta.get("processing_options") or {}
    if trained_preprocess:
        active_defaults = {
            "yaw_alignment_mode": "manual",
            "compass_calibration_duration_sec": 10.0,
            "compass_min_speed_ms": 3.0,
        }
        for key in ("yaw_alignment_mode", "compass_calibration_duration_sec", "compass_min_speed_ms"):
            active_value = active_preprocess.get(key, active_defaults[key])
            if trained_preprocess.get(key) != active_value:
                raise SpeedModelError(
                    "Active IMU preprocessing does not match the model's training settings "
                    f"for '{key}'. Re-run Phase 3 with matching options or retrain the model."
                )

    t_vals = pd.to_numeric(imu_df["t_sec"], errors="coerce").to_numpy(dtype=float)
    if len(t_vals) < 4 or not np.all(np.isfinite(t_vals)) or t_vals[0] < 0.0 or np.any(np.diff(t_vals) <= 0):
        raise SpeedModelError(
            "Preprocessed IMU timestamps are invalid, negative, or non-monotonic. "
            "Re-run Phase 3 IMU Preprocessing first."
        )

    feat_df, feature_names = extract_imu_window_features(
        imu_df,
        sampling_rate_hz=float(imu_meta["sampling_rate_hz"]),
        window_sec=float(bundle["window_sec"]),
    )
    if feature_names != bundle["feature_names"]:
        feat_df = feat_df[bundle["feature_names"]]

    residual_std = float(bundle["meta"].get("training_residual_std_ms", 0.0))
    preds, pred_std = _predict_speed_with_uncertainty(
        bundle["pipeline"], feat_df, residual_std
    )

    out_df = pd.DataFrame(
        {
            "t_sec": imu_df["t_sec"],
            "trip_id": imu_df["trip_id"] if "trip_id" in imu_df.columns else "active",
            "pred_speed_ms": np.round(preds, 4),
            "pred_speed_std_ms": np.round(pred_std, 4),
        }
    )

    eval_metrics = None
    active_trip_id = str(out_df["trip_id"].iloc[0]) if len(out_df) > 0 else ""
    trained_on_active = active_trip_id in (bundle["meta"].get("train_trips") or [])

    if "ref_speed_ms" in imu_df.columns and imu_df["ref_speed_ms"].notna().any():
        out_df["ref_speed_ms"] = imu_df["ref_speed_ms"]
        valid = imu_df["ref_speed_ms"].notna() & (imu_df["ref_speed_ms"] >= 0)
        if valid.sum() >= 2:
            y_ref = imu_df.loc[valid, "ref_speed_ms"].to_numpy(dtype=float)
            y_hat = preds[valid.to_numpy()]
            eval_metrics = _compute_regression_metrics(y_ref, y_hat, float(np.mean(y_ref)))

    out_df.to_csv(processed_dir / "predicted_speed.csv", index=False)

    summary = {
        "predicted_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_filename": imu_meta.get("source_filename"),
        "trip_id": active_trip_id,
        "trained_on_this_trip": trained_on_active,
        "sample_count": int(len(out_df)),
        "mean_pred_speed_ms": round(float(np.mean(preds)), 3),
        "max_pred_speed_ms": round(float(np.max(preds)), 3),
        "mean_pred_speed_std_ms": round(float(np.mean(pred_std)), 4),
        "speed_uncertainty_method": bundle["meta"].get("speed_uncertainty_method"),
        "evaluation_vs_reference": eval_metrics,
    }
    (processed_dir / "predicted_speed_meta.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def load_speed_status_and_series(
    processed_dir: Path,
    models_dir: Path,
    max_points: int = 800,
) -> dict[str, Any]:
    """Load available trips, trained model metadata, test series, and active prediction series."""
    processed_dir = Path(processed_dir)
    models_dir = Path(models_dir)

    trips = list_configured_trips(processed_dir)
    model_meta_path = models_dir / "speed_model_meta.json"
    model_meta = (
        json.loads(model_meta_path.read_text(encoding="utf-8"))
        if model_meta_path.is_file()
        else None
    )

    test_series = None
    test_csv = processed_dir / "speed_test_predictions.csv"
    if test_csv.is_file():
        test_columns = {
            "sample_idx",
            "trip_id",
            "t_sec",
            "ref_speed_ms",
            "pred_speed_ms",
            "pred_speed_std_ms",
        }
        df_t = pd.read_csv(test_csv, usecols=lambda column: column in test_columns)
        step = max(1, len(df_t) // max_points)
        v = df_t.iloc[::step]
        test_series = {
            "sample_idx": v["sample_idx"].astype(int).tolist(),
            "trip_id": v["trip_id"].astype(str).tolist(),
            "t_sec": v["t_sec"].round(2).tolist(),
            "ref_speed_ms": v["ref_speed_ms"].round(3).tolist(),
            "pred_speed_ms": v["pred_speed_ms"].round(3).tolist(),
            "pred_speed_std_ms": (
                v["pred_speed_std_ms"].round(3).tolist()
                if "pred_speed_std_ms" in v.columns
                else None
            ),
        }

    active_pred_meta = None
    active_pred_series = None
    pred_meta_path = processed_dir / "predicted_speed_meta.json"
    pred_csv = processed_dir / "predicted_speed.csv"
    if pred_meta_path.is_file() and pred_csv.is_file():
        active_pred_meta = json.loads(pred_meta_path.read_text(encoding="utf-8"))
        prediction_columns = {
            "t_sec",
            "pred_speed_ms",
            "pred_speed_std_ms",
            "ref_speed_ms",
        }
        df_p = pd.read_csv(pred_csv, usecols=lambda column: column in prediction_columns)
        step = max(1, len(df_p) // max_points)
        vp = df_p.iloc[::step]
        active_pred_series = {
            "t_sec": vp["t_sec"].round(2).tolist(),
            "pred_speed_ms": vp["pred_speed_ms"].round(3).tolist(),
            "pred_speed_std_ms": (
                vp["pred_speed_std_ms"].round(3).tolist()
                if "pred_speed_std_ms" in vp.columns
                else None
            ),
            "ref_speed_ms": (
                [None if pd.isna(x) else round(float(x), 3) for x in vp["ref_speed_ms"]]
                if "ref_speed_ms" in vp.columns
                else None
            ),
        }

    return {
        "supported_models": SUPPORTED_MODELS,
        "available_trips": trips,
        "model_ready": model_meta is not None and (models_dir / "speed_model.joblib").is_file(),
        "model_meta": model_meta,
        "test_series": test_series,
        "active_prediction_meta": active_pred_meta,
        "active_prediction_series": active_pred_series,
    }
