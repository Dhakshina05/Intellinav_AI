"""
AI-Based Speed Prediction REST API (Phase 4).
"""

from pathlib import Path
from flask import Blueprint, current_app, jsonify, request

from intellinav.services.speed_model import (
    SpeedModelError,
    load_speed_status_and_series,
    predict_speed_for_active_trip,
    train_and_evaluate_speed_model,
)

speed_api_bp = Blueprint("speed_api", __name__, url_prefix="/api/speed")


def _get_dirs() -> tuple[Path, Path, Path, Path]:
    """Return configured raw, uploads, processed, and models directories."""
    return (
        Path(current_app.config["RAW_DATA_DIR"]),
        Path(current_app.config["UPLOAD_FOLDER"]),
        Path(current_app.config["PROCESSED_DATA_DIR"]),
        Path(current_app.config["MODELS_DIR"]),
    )


@speed_api_bp.route("/status", methods=["GET"])
def get_speed_status():
    """Return configured trips, trained Joblib model metadata, and prediction series."""
    _, _, processed_dir, models_dir = _get_dirs()
    data = load_speed_status_and_series(processed_dir, models_dir)
    data["active_imu_ready"] = (processed_dir / "preprocessed_imu.csv").is_file()
    return jsonify(data), 200


@speed_api_bp.route("/train", methods=["POST"])
def train_speed_model_endpoint():
    """Train a Scikit-learn speed model on selected training trips and evaluate on held-out test trips."""
    if not request.is_json:
        return jsonify({"error": "Invalid Content-Type", "message": "Expected application/json."}), 400

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Malformed JSON", "message": "Request body must be a JSON object."}), 400

    train_trips = payload.get("train_trips")
    test_trips = payload.get("test_trips")
    model_type = str(payload.get("model_type", "random_forest"))
    window_sec = payload.get("window_sec", 2.0)
    preprocess_options = payload.get("preprocess_options")

    if not isinstance(train_trips, list) or not isinstance(test_trips, list):
        return (
            jsonify(
                {
                    "error": "Validation Error",
                    "message": "'train_trips' and 'test_trips' must be lists of trip keys.",
                }
            ),
            400,
        )

    raw_dir, uploads_dir, processed_dir, models_dir = _get_dirs()
    try:
        train_and_evaluate_speed_model(
            raw_dir=raw_dir,
            uploads_dir=uploads_dir,
            processed_dir=processed_dir,
            models_dir=models_dir,
            train_trip_keys=train_trips,
            test_trip_keys=test_trips,
            model_type=model_type,
            window_sec=float(window_sec),
            preprocess_options=preprocess_options,
        )
        status_payload = load_speed_status_and_series(processed_dir, models_dir)
        status_payload["active_imu_ready"] = (processed_dir / "preprocessed_imu.csv").is_file()
    except (SpeedModelError, ValueError, TypeError) as exc:
        return jsonify({"error": "Speed Training Error", "message": str(exc)}), 400

    return jsonify({"status": "trained", **status_payload}), 200


@speed_api_bp.route("/predict", methods=["POST"])
def predict_active_trip_endpoint():
    """Run IMU-only speed inference on the active preprocessed IMU dataset."""
    _, _, processed_dir, models_dir = _get_dirs()
    try:
        predict_speed_for_active_trip(processed_dir=processed_dir, models_dir=models_dir)
        status_payload = load_speed_status_and_series(processed_dir, models_dir)
        status_payload["active_imu_ready"] = (processed_dir / "preprocessed_imu.csv").is_file()
    except SpeedModelError as exc:
        return jsonify({"error": "Speed Prediction Error", "message": str(exc)}), 400

    return jsonify({"status": "predicted", **status_payload}), 200
