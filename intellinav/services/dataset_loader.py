"""
Configurable Dataset Loader & Schema Inspector for IntelliNav AI (Phase 2).

Design principles:
1. Never assume column names: inspect every file's actual headers, dtypes,
   missing values, and sample rows before mapping columns.
2. Support real IO-VNBD schemas (observed directly in onyekpeu/IO-VNBD) as
   optional auto-suggestions, while allowing full user customization for any
   uploaded CSV, TXT, or JSON sensor log.
3. Enforce strict input validation and return actionable error messages.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from werkzeug.utils import secure_filename


class DatasetValidationError(ValueError):
    """Raised when an uploaded or selected dataset fails validation."""


# Canonical semantic roles used across IntelliNav AI modules.
# 'reference_only' fields are NEVER used as live ML inputs during GNSS outages.
SEMANTIC_FIELDS: list[dict[str, Any]] = [
    {
        "key": "timestamp",
        "label": "Timestamp / Elapsed Time",
        "group": "time",
        "required": True,
        "reference_only": False,
        "expect_numeric": False,
        "description": "Elapsed time (ms or s) or datetime timestamp for ordering & sampling rate.",
    },
    {
        "key": "acc_x",
        "label": "Accelerometer X",
        "group": "imu",
        "required": True,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Smartphone accelerometer X axis (typically m/s^2).",
    },
    {
        "key": "acc_y",
        "label": "Accelerometer Y",
        "group": "imu",
        "required": True,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Smartphone accelerometer Y axis (typically m/s^2).",
    },
    {
        "key": "acc_z",
        "label": "Accelerometer Z",
        "group": "imu",
        "required": True,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Smartphone accelerometer Z axis (typically m/s^2).",
    },
    {
        "key": "gyro_x",
        "label": "Gyroscope X / Yaw",
        "group": "imu",
        "required": True,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Angular rate around X or Yaw axis (typically rad/s).",
    },
    {
        "key": "gyro_y",
        "label": "Gyroscope Y / Pitch",
        "group": "imu",
        "required": True,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Angular rate around Y or Pitch axis (typically rad/s).",
    },
    {
        "key": "gyro_z",
        "label": "Gyroscope Z / Roll",
        "group": "imu",
        "required": True,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Angular rate around Z or Roll axis (typically rad/s).",
    },
    {
        "key": "gravity_x",
        "label": "Gravity X (Optional)",
        "group": "imu_optional",
        "required": False,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Estimated gravity component along X axis.",
    },
    {
        "key": "gravity_y",
        "label": "Gravity Y (Optional)",
        "group": "imu_optional",
        "required": False,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Estimated gravity component along Y axis.",
    },
    {
        "key": "gravity_z",
        "label": "Gravity Z (Optional)",
        "group": "imu_optional",
        "required": False,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Estimated gravity component along Z axis.",
    },
    {
        "key": "mag_x",
        "label": "Magnetometer X (Optional)",
        "group": "imu_optional",
        "required": False,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Magnetic field component along the phone X axis, used for compass yaw calibration.",
    },
    {
        "key": "mag_y",
        "label": "Magnetometer Y (Optional)",
        "group": "imu_optional",
        "required": False,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Magnetic field component along the phone Y axis, used for compass yaw calibration.",
    },
    {
        "key": "mag_z",
        "label": "Magnetometer Z (Optional)",
        "group": "imu_optional",
        "required": False,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Magnetic field component along the phone Z axis, used for tilt-compensated compass yaw.",
    },
    {
        "key": "orient_azimuth",
        "label": "Orientation Azimuth / Yaw (Optional)",
        "group": "imu_optional",
        "required": False,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Device orientation azimuth/yaw angle (degrees).",
    },
    {
        "key": "orient_pitch",
        "label": "Orientation Pitch (Optional)",
        "group": "imu_optional",
        "required": False,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Device orientation pitch angle (degrees).",
    },
    {
        "key": "orient_roll",
        "label": "Orientation Roll (Optional)",
        "group": "imu_optional",
        "required": False,
        "reference_only": False,
        "expect_numeric": True,
        "description": "Device orientation roll angle (degrees).",
    },
    {
        "key": "gnss_lat",
        "label": "GNSS Latitude (Reference / Fusion)",
        "group": "gnss_reference",
        "required": False,
        "reference_only": True,
        "expect_numeric": True,
        "description": "Latitude in degrees (masked during simulated GNSS outages).",
    },
    {
        "key": "gnss_lon",
        "label": "GNSS Longitude (Reference / Fusion)",
        "group": "gnss_reference",
        "required": False,
        "reference_only": True,
        "expect_numeric": True,
        "description": "Longitude in degrees (masked during simulated GNSS outages).",
    },
    {
        "key": "gnss_alt",
        "label": "GNSS Altitude (Optional Reference)",
        "group": "gnss_reference",
        "required": False,
        "reference_only": True,
        "expect_numeric": True,
        "description": "Altitude / height above sea level.",
    },
    {
        "key": "gnss_speed",
        "label": "Reference Speed (Training Label / Eval)",
        "group": "gnss_reference",
        "required": False,
        "reference_only": True,
        "expect_numeric": True,
        "description": "Reference vehicle/GPS speed used ONLY as ML training label & evaluation ground truth.",
    },
    {
        "key": "gnss_heading",
        "label": "GNSS Heading / Orientation (Reference)",
        "group": "gnss_reference",
        "required": False,
        "reference_only": True,
        "expect_numeric": True,
        "description": "GNSS course/heading in degrees (masked during outages).",
    },
    {
        "key": "gnss_accuracy",
        "label": "GNSS Accuracy (Optional Reference)",
        "group": "gnss_reference",
        "required": False,
        "reference_only": True,
        "expect_numeric": True,
        "description": "Estimated horizontal GPS accuracy in meters.",
    },
    {
        "key": "gnss_satellites",
        "label": "GNSS Satellites (Optional Reference)",
        "group": "gnss_reference",
        "required": False,
        "reference_only": True,
        "expect_numeric": False,
        "description": "Visible satellites count or ratio (e.g. '27 / 28').",
    },
    {
        "key": "trip_id",
        "label": "Trip / Drive ID Column (Optional)",
        "group": "metadata",
        "required": False,
        "reference_only": False,
        "expect_numeric": False,
        "description": "Optional trip column; if unmapped, the filename is used as the trip ID.",
    },
]

SEMANTIC_FIELD_MAP = {field["key"]: field for field in SEMANTIC_FIELDS}

# Observed schemas from inspecting onyekpeu/IO-VNBD CSV files directly.
# Used ONLY for auto-suggesting mappings when matching headers actually exist in a file.
IOVNBD_PRESETS: dict[str, dict[str, Any]] = {
    "iovnbd_smartphone_xyz": {
        "label": "IO-VNBD Smartphone S-Dataset (Gyro X/Y/Z)",
        "default_time_unit": "ms",
        "default_speed_unit": "ms",  # header says Kmh but values are m/s (verified vs VBOX)
        "mapping": {
            "timestamp": "TIME SINCE START (ms)",
            "acc_x": "ACCELEROMETER X (m/s²)",
            "acc_y": "ACCELEROMETER Y (m/s²)",
            "acc_z": "ACCELEROMETER Z (m/s²)",
            "gyro_x": "GYROSCOPE X (rad/s)",
            "gyro_y": "GYROSCOPE Y (rad/s)",
            "gyro_z": "GYROSCOPE Z (rad/s)",
            "gravity_x": "GRAVITY X (m/s²)",
            "gravity_y": "GRAVITY Y (m/s²)",
            "gravity_z": "GRAVITY Z (m/s²)",
            "mag_x": "MAGNETIC FIELD X (μT)",
            "mag_y": "MAGNETIC FIELD Y (μT)",
            "mag_z": "MAGNETIC FIELD Z (μT)",
            "orient_azimuth": "ORIENTATION (Azimuth) (°)",
            "orient_pitch": "ORIENTATION (Pitch) (°)",
            "orient_roll": "ORIENTATION (Roll ) (°)",
            "gnss_lat": "GPS LATITUDE (degrees)",
            "gnss_lon": "GPS LONGITUDE (degrees)",
            "gnss_alt": "GPS ALTITUDE (m)",
            "gnss_speed": "GPS SPEED (Kmh)",
            "gnss_heading": "GPS ORIENTATION (°)",
            "gnss_accuracy": "GPS ACCURACY (m)",
            "gnss_satellites": "GPS SATELLITES IN RANGE",
        },
    },
    "iovnbd_smartphone_ypr": {
        "label": "IO-VNBD Smartphone S-Dataset (Categorised Yaw/Pitch/Roll)",
        "default_time_unit": "ms",
        "default_speed_unit": "ms",  # header says Kmh but values are m/s (verified vs VBOX)
        "mapping": {
            "timestamp": "TIME SINCE START (ms)",
            "acc_x": "ACCELEROMETER X (m/s²)",
            "acc_y": "ACCELEROMETER Y (m/s²)",
            "acc_z": "ACCELEROMETER Z (m/s²)",
            "gyro_x": "GYROSCOPE Yaw (rad/s)",
            "gyro_y": "GYROSCOPE Pitch (rad/s)",
            "gyro_z": "GYROSCOPE Roll (rad/s)",
            "gravity_x": "GRAVITY X (m/s²)",
            "gravity_y": "GRAVITY Y (m/s²)",
            "gravity_z": "GRAVITY Z (m/s²)",
            "mag_x": "MAGNETIC FIELD X (μT)",
            "mag_y": "MAGNETIC FIELD Y (μT)",
            "mag_z": "MAGNETIC FIELD Z (μT)",
            "orient_azimuth": "ORIENTATION (Yaw) (°)",
            "orient_pitch": "ORIENTATION (Pitch) (°)",
            "orient_roll": "ORIENTATION (Roll ) (°)",
            "gnss_lat": "GPS LATITUDE (degrees)",
            "gnss_lon": "GPS LONGITUDE (degrees)",
            "gnss_alt": "GPS ALTITUDE (m)",
            "gnss_speed": "GPS SPEED (Kmh)",
            "gnss_heading": "GPS ORIENTATION (°)",
            "gnss_accuracy": "GPS ACCURACY (m)",
            "gnss_satellites": "GPS SATELLITES IN RANGE",
        },
    },
}

# Exact small-to-medium sample trips observed on onyekpeu/IO-VNBD (Git LFS media URLs)
IOVNBD_SAMPLE_CATALOG: dict[str, dict[str, str]] = {
    "S-S3b.csv": {
        "label": "IO-VNBD Smartphone Trip S-S3b (1.24 MB, Uncategorised S-Dataset)",
        "url": (
            "https://media.githubusercontent.com/media/onyekpeu/IO-VNBD/master/"
            "Synchronised%20V%20abd%20S%20datasets/Uncategorised%20IOVNB%20Dataset/S-Dataset/S-S3b.csv"
        ),
    },
    "S-S3a.csv": {
        "label": "IO-VNBD Smartphone Trip S-S3a (4.51 MB, Uncategorised S-Dataset)",
        "url": (
            "https://media.githubusercontent.com/media/onyekpeu/IO-VNBD/master/"
            "Synchronised%20V%20abd%20S%20datasets/Uncategorised%20IOVNB%20Dataset/S-Dataset/S-S3a.csv"
        ),
    },
    "S-S1.csv": {
        "label": "IO-VNBD Smartphone Trip S-S1 (9.55 MB, Uncategorised S-Dataset)",
        "url": (
            "https://media.githubusercontent.com/media/onyekpeu/IO-VNBD/master/"
            "Synchronised%20V%20abd%20S%20datasets/Uncategorised%20IOVNB%20Dataset/S-Dataset/S-S1.csv"
        ),
    },
}

# Fallback normalized token matching (used ONLY against actual columns present in a file)
_SYNONYM_PATTERNS: dict[str, list[str]] = {
    "timestamp": [r"time\s*since\s*start", r"^timestamp$", r"^time$", r"^time_s$", r"^t$"],
    "acc_x": [r"accelerometer\s*x", r"^acc_?x$", r"^ax$"],
    "acc_y": [r"accelerometer\s*y", r"^acc_?y$", r"^ay$"],
    "acc_z": [r"accelerometer\s*z", r"^acc_?z$", r"^az$"],
    "gyro_x": [r"gyroscope\s*(x|yaw)", r"^gyro_?x$", r"^gx$"],
    "gyro_y": [r"gyroscope\s*(y|pitch)", r"^gyro_?y$", r"^gy$"],
    "gyro_z": [r"gyroscope\s*(z|roll)", r"^gyro_?z$", r"^gz$"],
    "gravity_x": [r"gravity\s*x", r"^grav_?x$"],
    "gravity_y": [r"gravity\s*y", r"^grav_?y$"],
    "gravity_z": [r"gravity\s*z", r"^grav_?z$"],
    "mag_x": [r"(magnetic|magnetometer)\s*(field)?\s*x", r"^mag_?x$"],
    "mag_y": [r"(magnetic|magnetometer)\s*(field)?\s*y", r"^mag_?y$"],
    "mag_z": [r"(magnetic|magnetometer)\s*(field)?\s*z", r"^mag_?z$"],
    "orient_azimuth": [r"orientation\s*\(?(azimuth|yaw)", r"^azimuth$", r"^yaw$"],
    "orient_pitch": [r"orientation\s*\(?pitch", r"^pitch$"],
    "orient_roll": [r"orientation\s*\(?roll", r"^roll$"],
    "gnss_lat": [r"(gps|gnss)?\s*latitude", r"^lat$"],
    "gnss_lon": [r"(gps|gnss)?\s*longitude", r"^lon$", r"^lng$"],
    "gnss_alt": [r"(gps|gnss)?\s*(altitude|height)", r"^alt$"],
    "gnss_speed": [r"(gps|gnss)?\s*(speed|velocity)", r"^speed$"],
    "gnss_heading": [r"(gps|gnss)?\s*(orientation|heading)", r"^heading$"],
    "gnss_accuracy": [r"(gps|gnss)?\s*accuracy"],
    "gnss_satellites": [r"satellites"],
    "trip_id": [r"^trip_?id$", r"^drive_?id$"],
}


def resolve_dataset_path(source: str, filename: str, raw_dir: Path, uploads_dir: Path) -> Path:
    """
    Safely resolve a dataset file path inside either data/raw or data/uploads.

    Prevents directory traversal attacks and validates filename safety.
    """
    if source not in {"raw", "uploads"}:
        raise DatasetValidationError("Dataset source must be either 'raw' or 'uploads'.")

    if not filename or not isinstance(filename, str):
        raise DatasetValidationError("A valid filename must be provided.")

    base_dir = Path(raw_dir if source == "raw" else uploads_dir).resolve()
    safe_name = Path(filename).name
    if safe_name != filename or safe_name.startswith("."):
        raise DatasetValidationError(f"Invalid filename '{filename}'.")

    candidate = (base_dir / safe_name).resolve()
    if not candidate.is_relative_to(base_dir):
        raise DatasetValidationError("Invalid file path outside allowed data directory.")

    if not candidate.is_file():
        raise DatasetValidationError(f"File '{safe_name}' was not found in data/{source}.")

    return candidate


def _normalize_header(col_name: Any) -> str:
    """
    Clean whitespace and common encoding artifacts from column headers.

    For example, IO-VNBD CSVs frequently include leading/trailing spaces and
    replacement characters for '²' or '°' depending on file encoding.
    """
    text = str(col_name).strip()
    text = text.replace("\ufffd", "²")
    # Collapse repeated internal spaces while keeping single spaces
    text = re.sub(r"\s+", " ", text)
    return text


def _detect_delimiter(sample_text: str) -> str:
    """Detect CSV/TXT delimiter safely, defaulting to comma."""
    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ","


def read_tabular_file(file_path: Path) -> tuple[pd.DataFrame, list[str], str]:
    """
    Load a CSV, TXT, or JSON tabular sensor file into a DataFrame.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with whitespace-normalized column names.
    raw_columns : list[str]
        Exact column headers as found in the source file before trimming.
    encoding_used : str
        Encoding or format used to read the file.
    """
    if not file_path.is_file():
        raise DatasetValidationError(f"File not found: {file_path.name}")

    if file_path.stat().st_size == 0:
        raise DatasetValidationError(f"File '{file_path.name}' is empty (0 bytes).")

    ext = file_path.suffix.lower().lstrip(".")
    if ext not in {"csv", "txt", "json"}:
        raise DatasetValidationError(
            f"Unsupported file extension '.{ext}'. Supported formats: .csv, .txt, .json."
        )

    if ext == "json":
        try:
            raw_text = file_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DatasetValidationError(f"Invalid JSON file '{file_path.name}': {exc}") from exc

        if isinstance(parsed, list):
            df = pd.DataFrame(parsed)
        elif isinstance(parsed, dict) and "records" in parsed and isinstance(parsed["records"], list):
            df = pd.DataFrame(parsed["records"])
        elif isinstance(parsed, dict):
            df = pd.DataFrame(parsed)
        else:
            raise DatasetValidationError(
                "JSON dataset must be an array of row objects or an object of column arrays."
            )
        encoding_used = "utf-8 (json)"
    else:
        df = None
        encoding_used = ""
        last_error: Exception | None = None

        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                with file_path.open("r", encoding=enc, errors="strict") as handle:
                    sample = handle.read(4096)
                delimiter = _detect_delimiter(sample)
                df = pd.read_csv(file_path, encoding=enc, sep=delimiter, low_memory=False)
                encoding_used = enc
                break
            except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
                last_error = exc
                continue

        if df is None:
            raise DatasetValidationError(
                f"Could not parse '{file_path.name}' as a valid delimited table: {last_error}"
            )

    if df.empty or len(df) < 2:
        raise DatasetValidationError(
            f"Dataset '{file_path.name}' must contain at least 2 data rows for inspection."
        )

    if len(df.columns) < 2:
        raise DatasetValidationError(
            f"Dataset '{file_path.name}' must contain at least 2 columns (found {len(df.columns)})."
        )

    raw_columns = [str(c) for c in df.columns]
    normalized = [_normalize_header(c) for c in raw_columns]

    # Ensure unique normalized headers if source had duplicates after stripping
    seen: dict[str, int] = {}
    unique_cols: list[str] = []
    for col in normalized:
        if col in seen:
            seen[col] += 1
            unique_cols.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 0
            unique_cols.append(col)

    df.columns = unique_cols
    return df, raw_columns, encoding_used


def _json_safe_value(value: Any) -> Any:
    """Convert numpy/pandas scalars and NaN/Inf values into JSON-safe Python objects."""
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        if np.isnan(value) or np.isinf(value):
            return None
        return round(float(value), 6)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if pd.isna(value):
        return None
    return str(value)


def _match_column_case_insensitive(target: str, columns: list[str]) -> str | None:
    """Match a target column name against actual columns cleanly."""
    if target in columns:
        return target
    target_norm = _normalize_header(target).lower()
    for col in columns:
        if col.lower() == target_norm:
            return col
    return None


def suggest_mapping_for_columns(columns: list[str]) -> tuple[str | None, dict[str, str], dict[str, str]]:
    """
    Detect whether actual columns match an observed IO-VNBD schema or suggest
    candidate mappings strictly from columns present in the file.
    """
    best_preset_id: str | None = None
    best_score = 0
    best_mapping: dict[str, str] = {}

    for preset_id, preset in IOVNBD_PRESETS.items():
        matched: dict[str, str] = {}
        for sem_key, col_name in preset["mapping"].items():
            actual = _match_column_case_insensitive(col_name, columns)
            if actual:
                matched[sem_key] = actual
        if len(matched) > best_score:
            best_score = len(matched)
            best_preset_id = preset_id
            best_mapping = matched

    # Only report a preset match if core IMU + time columns matched
    core_keys = {"timestamp", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"}
    if core_keys.issubset(best_mapping.keys()) and best_preset_id:
        preset_cfg = IOVNBD_PRESETS[best_preset_id]
        return (
            best_preset_id,
            best_mapping,
            {
                "time_unit": preset_cfg["default_time_unit"],
                "speed_unit": preset_cfg["default_speed_unit"],
            },
        )

    # Otherwise, match only unambiguous column names actually present in this file
    heuristic_mapping: dict[str, str] = {}
    used_cols: set[str] = set()
    for sem_key, patterns in _SYNONYM_PATTERNS.items():
        for col in columns:
            if col in used_cols:
                continue
            col_lower = col.lower()
            if any(re.search(pat, col_lower) for pat in patterns):
                heuristic_mapping[sem_key] = col
                used_cols.add(col)
                break

    # Infer unit defaults only from column label text if present
    ts_col = heuristic_mapping.get("timestamp", "").lower()
    speed_col = heuristic_mapping.get("gnss_speed", "").lower()
    time_unit = "ms" if "(ms)" in ts_col else ("s" if "(s" in ts_col else "s")
    speed_unit = "kmh" if ("kmh" in speed_col or "km/h" in speed_col or "km/hr" in speed_col) else "ms"

    return None, heuristic_mapping, {"time_unit": time_unit, "speed_unit": speed_unit}


def inspect_dataset_file(file_path: Path, max_preview_rows: int = 10) -> dict[str, Any]:
    """
    Inspect a dataset file and return its exact schema, summary statistics,
    sample rows, and auto-suggested column mapping.
    """
    df, raw_columns, encoding_used = read_tabular_file(file_path)
    columns = list(df.columns)

    column_profiles: list[dict[str, Any]] = []
    for idx, col in enumerate(columns):
        series = df[col]
        null_count = int(series.isna().sum())
        non_null_count = int(len(series) - null_count)

        numeric_series = pd.to_numeric(series, errors="coerce")
        numeric_valid = int(numeric_series.notna().sum())
        is_numeric = numeric_valid >= max(1, int(0.8 * max(1, non_null_count)))

        numeric_stats = None
        if is_numeric and numeric_valid > 0:
            numeric_stats = {
                "min": _json_safe_value(numeric_series.min()),
                "max": _json_safe_value(numeric_series.max()),
                "mean": _json_safe_value(numeric_series.mean()),
            }

        samples = [_json_safe_value(v) for v in series.dropna().head(3).tolist()]
        column_profiles.append(
            {
                "index": idx,
                "name": col,
                "raw_name": raw_columns[idx],
                "dtype": str(series.dtype),
                "is_numeric": is_numeric,
                "non_null_count": non_null_count,
                "null_count": null_count,
                "sample_values": samples,
                "numeric_stats": numeric_stats,
            }
        )

    preview_df = df.head(max_preview_rows)
    preview_rows = [
        {col: _json_safe_value(row[col]) for col in columns}
        for _, row in preview_df.iterrows()
    ]

    detected_preset_id, suggested_mapping, suggested_units = suggest_mapping_for_columns(columns)

    return {
        "filename": file_path.name,
        "file_size_bytes": file_path.stat().st_size,
        "encoding": encoding_used,
        "row_count": int(len(df)),
        "column_count": int(len(columns)),
        "columns": column_profiles,
        "preview_rows": preview_rows,
        "detected_preset_id": detected_preset_id,
        "detected_preset_label": (
            IOVNBD_PRESETS[detected_preset_id]["label"] if detected_preset_id else None
        ),
        "suggested_mapping": suggested_mapping,
        "suggested_units": suggested_units,
        "semantic_fields": SEMANTIC_FIELDS,
    }


def repair_and_normalize_timestamps(
    df: pd.DataFrame,
    timestamp_col: str,
    time_unit: str,
    min_valid_rows: int = 2,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """
    Parse timestamps, drop invalid entries, detect and unwrap logger clock resets,
    sort any remaining out-of-order rows, deduplicate repeated timestamps, and
    normalize to strictly monotonic elapsed seconds starting at 0.0.
    """
    series = df[timestamp_col]
    if time_unit == "iso":
        cleaned = series.astype(str).str.replace(r":(\d{3})$", r".\1", regex=True)
        parsed = pd.to_datetime(cleaned, errors="coerce")
        if parsed.dtype == object:
            parsed = pd.to_datetime(cleaned, errors="coerce", utc=True)
        valid_mask = parsed.notna().to_numpy()
        if int(np.sum(valid_mask)) < min_valid_rows:
            raise DatasetValidationError(
                f"Timestamp column contains fewer than {min_valid_rows} valid datetimes."
            )
        valid_dt = parsed[valid_mask]
        t_abs = (valid_dt - valid_dt.min()).dt.total_seconds().to_numpy(dtype=float)
    else:
        numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        valid_mask = np.isfinite(numeric)
        if int(np.sum(valid_mask)) < min_valid_rows:
            raise DatasetValidationError(
                f"Timestamp column contains fewer than {min_valid_rows} valid finite numeric values."
            )
        scale = 0.001 if time_unit == "ms" else 1.0
        t_abs = numeric[valid_mask] * scale

    dropped_invalid_count = int(len(df) - int(np.sum(valid_mask)))
    df_clean = df.loc[valid_mask].reset_index(drop=True)

    raw_diffs = np.diff(t_abs)
    raw_neg_indices = np.where(raw_diffs < 0)[0]
    positive_raw = raw_diffs[raw_diffs > 0]
    fallback_dt = float(np.median(positive_raw)) if len(positive_raw) > 0 else 0.1

    # Detect genuine logger clock resets (sustained monotonic run before & after a sharp drop near 0)
    resets_repaired = 0
    reset_events: list[dict[str, Any]] = []
    last_reset_pos = 0
    i = 1
    while i < len(t_abs):
        if t_abs[i] < t_abs[i - 1]:
            run_before = i - last_reset_pos
            span_before = float(t_abs[i - 1] - t_abs[last_reset_pos]) if run_before > 1 else 0.0
            # Look ahead to see if post-drop values form a sustained advancing sequence
            look_end = min(len(t_abs), i + 25)
            after_diffs = np.diff(t_abs[i:look_end]) if (look_end - i) > 1 else np.array([])
            non_neg_after = int(np.sum(after_diffs >= 0)) if len(after_diffs) > 0 else 0
            is_sustained_reset = (
                run_before >= 10
                and span_before >= 1.0
                and (len(t_abs) - i) >= 10
                and non_neg_after >= int(0.8 * len(after_diffs))
                and (t_abs[i] <= 5.0 or t_abs[i] < 0.25 * t_abs[i - 1])
            )
            if is_sustained_reset:
                pre_diffs = np.diff(t_abs[last_reset_pos:i])
                pos_pre = pre_diffs[pre_diffs > 0]
                step_dt = float(np.median(pos_pre)) if len(pos_pre) > 0 else fallback_dt
                offset = float(t_abs[i - 1] + step_dt - t_abs[i])
                reset_events.append(
                    {
                        "row_index": int(i),
                        "before_sec": round(float(t_abs[i - 1]), 3),
                        "after_sec": round(float(t_abs[i]), 3),
                        "applied_offset_sec": round(offset, 3),
                    }
                )
                t_abs[i:] = t_abs[i:] + offset
                resets_repaired += 1
                last_reset_pos = i
        i += 1

    # Remaining backwards jumps are not repairable resets. Sorting would interleave
    # two different parts of the drive (this scrambled IO-VNBD S-S3b), so keep the
    # longest continuous forward-running segment instead and report what was dropped.
    out_of_order_count = int(np.sum(np.diff(t_abs) < 0))
    if out_of_order_count > 0:
        breaks = np.where(np.diff(t_abs) < 0)[0] + 1
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [len(t_abs)]))
        longest = int(np.argmax(ends - starts))
        s0, s1 = int(starts[longest]), int(ends[longest])
        df_clean = df_clean.iloc[s0:s1].reset_index(drop=True)
        t_abs = t_abs[s0:s1]

    # Deduplicate identical/non-advancing timestamps, keeping the first occurrence
    keep_mask = np.concatenate(([True], np.diff(t_abs) > 0))
    dropped_duplicate_count = int(len(t_abs) - int(np.sum(keep_mask)))
    if dropped_duplicate_count > 0:
        df_clean = df_clean.loc[keep_mask].reset_index(drop=True)
        t_abs = t_abs[keep_mask]

    if len(t_abs) < min_valid_rows:
        raise DatasetValidationError(
            f"Fewer than {min_valid_rows} unique advancing timestamps remain after cleaning."
        )

    t_sec = t_abs - t_abs[0]
    t_sec[0] = 0.0

    diffs = np.diff(t_sec)
    if len(diffs) == 0 or np.any(diffs <= 0) or float(t_sec[-1]) <= 0.0:
        raise DatasetValidationError(
            "Timestamps do not advance or yield non-positive trip duration after cleaning."
        )

    median_dt = float(np.median(diffs))
    freq_hz = round(1.0 / median_dt, 2) if median_dt > 0 else None
    duration_s = round(float(t_sec[-1] - t_sec[0]), 3)

    diag = {
        "duration_seconds": round(duration_s, 2),
        "median_dt_seconds": round(median_dt, 4),
        "estimated_hz": freq_hz,
        "monotonic_non_decreasing": bool(len(raw_neg_indices) == 0),
        "strictly_monotonic": bool(np.all(diffs > 0)),
        "out_of_order_count": out_of_order_count,
        "out_of_order_rows_reordered": out_of_order_count,
        "duplicate_timestamp_count": dropped_duplicate_count,
        "dropped_duplicate_timestamps": dropped_duplicate_count,
        "invalid_timestamp_count": dropped_invalid_count,
        "dropped_invalid_timestamps": dropped_invalid_count,
        "timestamp_resets_repaired": resets_repaired,
        "reset_events": reset_events,
        "t_min_sec": 0.0,
        "t_max_sec": duration_s,
    }
    return df_clean, t_sec, diag


def _detect_speed_unit_mismatch(
    df: pd.DataFrame,
    mapping: dict[str, str],
    declared_speed_unit: str,
    t_sec: np.ndarray,
) -> dict[str, Any]:
    """
    Cross-check declared speed_unit ('kmh' vs 'ms') against GNSS position displacement
    when lat/lon are present and the trip has moving segments.
    Returns diagnostic metadata and effective_speed_unit.
    """
    result = {
        "declared_speed_unit": declared_speed_unit,
        "effective_speed_unit": declared_speed_unit,
        "speed_unit_corrected": False,
        "median_raw_to_gnss_pos_ratio": None,
        "note": None,
    }
    if declared_speed_unit != "kmh":
        return result
    if not (mapping.get("gnss_lat") and mapping.get("gnss_lon") and mapping.get("gnss_speed")):
        return result

    lat = pd.to_numeric(df[mapping["gnss_lat"]], errors="coerce").to_numpy(dtype=float)
    lon = pd.to_numeric(df[mapping["gnss_lon"]], errors="coerce").to_numpy(dtype=float)
    spd = pd.to_numeric(df[mapping["gnss_speed"]], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(spd) & (np.abs(lat) > 1e-6)
    if int(np.sum(valid)) < 20:
        return result

    # Sample distinct GNSS coordinate updates
    chg = np.where((np.diff(lat) != 0) | (np.diff(lon) != 0))[0] + 1
    idx = np.concatenate(([0], chg))
    idx = idx[valid[idx]]
    if len(idx) < 8:
        return result

    lat0, lon0 = float(lat[idx[0]]), float(lon[idx[0]])
    cos_lat = max(0.1, math.cos(math.radians(lat0)))
    east = np.radians(lon[idx] - lon0) * 6378137.0 * cos_lat
    north = np.radians(lat[idx] - lat0) * 6378137.0
    dist = np.hypot(np.diff(east), np.diff(north))
    dt = np.diff(t_sec[idx])
    moving = (dt >= 0.5) & (dist >= 10.0)
    if int(np.sum(moving)) < 5:
        return result

    v_pos = dist[moving] / dt[moving]
    raw_spd = spd[idx[1:]][moving]
    good = (v_pos >= 2.0) & (raw_spd > 0.5)
    if int(np.sum(good)) < 5:
        return result

    ratio = float(np.median(raw_spd[good] / v_pos[good]))
    result["median_raw_to_gnss_pos_ratio"] = round(ratio, 3)
    # If column values match m/s (~1.0) rather than km/h (~3.6), flag and correct
    if 0.65 <= ratio <= 1.55:
        result["effective_speed_unit"] = "ms"
        result["speed_unit_corrected"] = True
        result["note"] = (
            f"Speed column '{mapping['gnss_speed']}' matches GNSS displacement speed in m/s "
            f"(median raw/GNSS ratio = {ratio:.2f} vs 3.6 for km/h); treating values as m/s."
        )
    return result


def _estimate_timing_summary(
    df: pd.DataFrame,
    timestamp_col: str,
    time_unit: str,
) -> dict[str, Any]:
    """Compute real duration, reset/ordering diagnostics, and sampling rate from timestamps."""
    _, _, diag = repair_and_normalize_timestamps(
        df, timestamp_col=timestamp_col, time_unit=time_unit, min_valid_rows=2
    )
    return diag


def validate_and_save_configuration(
    file_path: Path,
    source: str,
    mapping: dict[str, str],
    options: dict[str, Any],
    processed_dir: Path,
) -> dict[str, Any]:
    """
    Validate a user-submitted column mapping against the actual dataset file,
    compute real timing/trip diagnostics, and persist the active configuration.
    """
    if not isinstance(mapping, dict):
        raise DatasetValidationError("Field 'mapping' must be a JSON object.")

    df, _, encoding_used = read_tabular_file(file_path)
    actual_columns = set(df.columns)

    # Check required semantic fields
    missing_required = [
        f["label"]
        for f in SEMANTIC_FIELDS
        if f["required"] and not mapping.get(f["key"])
    ]
    if missing_required:
        raise DatasetValidationError(
            "Missing required column mappings: " + ", ".join(missing_required)
        )

    cleaned_mapping: dict[str, str] = {}
    used_source_cols: dict[str, str] = {}
    for sem_key, col_name in mapping.items():
        if not col_name:
            continue
        if sem_key not in SEMANTIC_FIELD_MAP:
            raise DatasetValidationError(f"Unknown semantic field '{sem_key}'.")
        if col_name not in actual_columns:
            raise DatasetValidationError(
                f"Mapped column '{col_name}' for '{sem_key}' does not exist in '{file_path.name}'."
            )
        if col_name in used_source_cols:
            raise DatasetValidationError(
                f"Column '{col_name}' is mapped twice ('{used_source_cols[col_name]}' and '{sem_key}')."
            )
        used_source_cols[col_name] = sem_key
        cleaned_mapping[sem_key] = col_name

        # Verify numeric parseability where required
        field_meta = SEMANTIC_FIELD_MAP[sem_key]
        if field_meta["expect_numeric"]:
            numeric = pd.to_numeric(df[col_name], errors="coerce")
            valid_ratio = float(numeric.notna().sum()) / float(len(df))
            if valid_ratio < 0.8:
                raise DatasetValidationError(
                    f"Column '{col_name}' mapped to '{field_meta['label']}' must be numeric "
                    f"(only {valid_ratio * 100:.1f}% numeric values)."
                )

    time_unit = str(options.get("time_unit", "ms"))
    if time_unit not in {"ms", "s", "iso"}:
        raise DatasetValidationError("Invalid 'time_unit'. Expected 'ms', 's', or 'iso'.")

    speed_unit = str(options.get("speed_unit", "kmh"))
    if speed_unit not in {"kmh", "ms"}:
        raise DatasetValidationError("Invalid 'speed_unit'. Expected 'kmh' or 'ms'.")

    df_clean, t_sec, timing_summary = repair_and_normalize_timestamps(
        df, timestamp_col=cleaned_mapping["timestamp"], time_unit=time_unit, min_valid_rows=2
    )
    unit_diag = _detect_speed_unit_mismatch(df_clean, cleaned_mapping, speed_unit, t_sec)
    effective_speed_unit = unit_diag["effective_speed_unit"]

    # Track missing value statistics across mapped numeric columns
    missing_counts: dict[str, int] = {}
    for sem_key, col_name in cleaned_mapping.items():
        field_meta = SEMANTIC_FIELD_MAP[sem_key]
        if field_meta["expect_numeric"]:
            miss = int(pd.to_numeric(df_clean[col_name], errors="coerce").isna().sum())
            missing_counts[col_name] = miss
    total_missing_handled = int(sum(missing_counts.values()))

    # Determine trip count / trip IDs for leakage-free splitting in Phase 4
    trip_col = cleaned_mapping.get("trip_id")
    default_trip_id = str(options.get("trip_id") or file_path.stem).strip() or file_path.stem
    if trip_col:
        unique_trips = [str(v) for v in df_clean[trip_col].dropna().unique().tolist()]
    else:
        unique_trips = [default_trip_id]

    has_gnss_coords = bool(cleaned_mapping.get("gnss_lat") and cleaned_mapping.get("gnss_lon"))
    has_ref_speed = bool(cleaned_mapping.get("gnss_speed"))

    config_record = {
        "configured_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "filename": file_path.name,
        "encoding": encoding_used,
        "raw_row_count": int(len(df)),
        "row_count": int(len(df_clean)),
        "column_count": int(len(df.columns)),
        "mapping": cleaned_mapping,
        "options": {
            "time_unit": time_unit,
            "speed_unit": effective_speed_unit,
            "declared_speed_unit": speed_unit,
            "trip_id": default_trip_id,
        },
        "timing": timing_summary,
        "unit_diagnostics": unit_diag,
        "cleaning_summary": {
            "duplicates_removed": timing_summary["dropped_duplicate_timestamps"],
            "invalid_timestamps_removed": timing_summary["dropped_invalid_timestamps"],
            "out_of_order_reordered": timing_summary["out_of_order_rows_reordered"],
            "timestamp_resets_repaired": timing_summary["timestamp_resets_repaired"],
            "missing_values_handled": total_missing_handled,
            "missing_by_column": missing_counts,
            "sampling_interval_sec": timing_summary["median_dt_seconds"],
            "normalization_used": (
                "Clock-reset unwrap + ascending sort + deduplication + t=0.0s origin; "
                "linear interpolation for missing numeric IMU samples; "
                "gravity-leveled frame alignment & StandardScaler in ML pipeline"
            ),
        },
        "trips_detected": unique_trips,
        "trip_count": len(unique_trips),
        "capabilities": {
            "imu_ready": True,
            "has_reference_speed": has_ref_speed,
            "has_gnss_coordinates": has_gnss_coords,
        },
    }

    configs_dir = Path(processed_dir) / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)

    safe_stem = secure_filename(f"{source}__{file_path.name}")
    (configs_dir / f"{safe_stem}.json").write_text(
        json.dumps(config_record, indent=2), encoding="utf-8"
    )

    active_path = Path(processed_dir) / "active_dataset.json"
    active_path.write_text(json.dumps(config_record, indent=2), encoding="utf-8")

    return config_record


def load_active_dataset_config(processed_dir: Path) -> dict[str, Any] | None:
    """Return the currently configured active dataset metadata, or None if not set."""
    active_path = Path(processed_dir) / "active_dataset.json"
    if not active_path.is_file():
        return None
    try:
        return json.loads(active_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def list_available_datasets(raw_dir: Path, uploads_dir: Path, processed_dir: Path) -> dict[str, Any]:
    """List supported dataset files in data/raw and data/uploads along with config state."""
    supported = {".csv", ".txt", ".json"}
    configs_dir = Path(processed_dir) / "configs"
    files: list[dict[str, Any]] = []

    for source_name, directory in (("raw", Path(raw_dir)), ("uploads", Path(uploads_dir))):
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file() or entry.suffix.lower() not in supported:
                continue
            stat = entry.stat()
            safe_cfg_name = secure_filename(f"{source_name}__{entry.name}") + ".json"
            is_configured = (configs_dir / safe_cfg_name).is_file()
            files.append(
                {
                    "source": source_name,
                    "filename": entry.name,
                    "size_bytes": stat.st_size,
                    "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                    "is_configured": is_configured,
                }
            )

    return {
        "files": files,
        "active_dataset": load_active_dataset_config(processed_dir),
        "sample_catalog": [
            {"filename": key, "label": val["label"]}
            for key, val in IOVNBD_SAMPLE_CATALOG.items()
        ],
    }
