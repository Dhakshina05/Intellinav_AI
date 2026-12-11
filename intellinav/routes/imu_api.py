"""
IMU preprocessing, denoising, orientation alignment, and monitoring REST API (Phase 3).
"""

from pathlib import Path
from flask import Blueprint, current_app, jsonify, request

from intellinav.services.dataset_loader import load_active_dataset_config
from intellinav.services.imu_preprocessor import (
    IMUPreprocessingError,
    load_preprocessed_summary_and_series,
    preprocess_active_dataset,
)

imu_api_bp = Blueprint("imu_api", __name__, url_prefix="/api/imu")


def _get_dirs() -> tuple[Path, Path, Path]:
    """Return configured raw, uploads, and processed directories."""
    return (
        Path(current_app.config["RAW_DATA_DIR"]),
        Path(current_app.config["UPLOAD_FOLDER"]),
        Path(current_app.config["PROCESSED_DATA_DIR"]),
    )


@imu_api_bp.route("/status", methods=["GET"])
def get_imu_status():
    """
    Return active dataset info, preprocessed IMU metadata, and chart-ready series
    if preprocessing has already been executed.
    """
    _, _, processed_dir = _get_dirs()
    active_dataset = load_active_dataset_config(processed_dir)
    result = load_preprocessed_summary_and_series(processed_dir)
    result["active_dataset"] = active_dataset
    return jsonify(result), 200


@imu_api_bp.route("/preprocess", methods=["POST"])
def run_imu_preprocessing():
    """
    Validate preprocessing options and run IMU denoising + orientation alignment
    on the currently active dataset.
    """
    if not request.is_json:
        return jsonify({"error": "Invalid Content-Type", "message": "Expected application/json."}), 400

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Malformed JSON", "message": "Request body must be a JSON object."}), 400

    raw_dir, uploads_dir, processed_dir = _get_dirs()
    try:
        meta = preprocess_active_dataset(
            raw_dir=raw_dir,
            uploads_dir=uploads_dir,
            processed_dir=processed_dir,
            options=payload,
        )
        data = load_preprocessed_summary_and_series(processed_dir)
    except (IMUPreprocessingError, ValueError, TypeError) as exc:
        return jsonify({"error": "IMU Preprocessing Error", "message": str(exc)}), 400

    return jsonify({"status": "preprocessed", "meta": meta, "series": data["series"]}), 200
