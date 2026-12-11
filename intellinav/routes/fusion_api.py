"""
GNSS & INS Sensor Fusion (Extended Kalman Filter) REST API (Phase 6).
"""

from pathlib import Path
from flask import Blueprint, current_app, jsonify, request

from intellinav.services.sensor_fusion import (
    SensorFusionError,
    load_fusion_status_and_series,
    run_ekf_fusion,
)

fusion_api_bp = Blueprint("fusion_api", __name__, url_prefix="/api/fusion")


@fusion_api_bp.route("/status", methods=["GET"])
def get_fusion_status():
    """Return EKF prerequisites, tuning metadata, and saved comparison series."""
    processed_dir = Path(current_app.config["PROCESSED_DATA_DIR"])
    return jsonify(load_fusion_status_and_series(processed_dir)), 200


@fusion_api_bp.route("/run", methods=["POST"])
def run_fusion_endpoint():
    """Validate EKF noise parameters and run GNSS/INS sensor fusion."""
    if not request.is_json:
        return jsonify({"error": "Invalid Content-Type", "message": "Expected application/json."}), 400

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Malformed JSON", "message": "Request body must be a JSON object."}), 400

    processed_dir = Path(current_app.config["PROCESSED_DATA_DIR"])
    try:
        run_ekf_fusion(processed_dir=processed_dir, options=payload)
        result = load_fusion_status_and_series(processed_dir)
    except (SensorFusionError, ValueError, TypeError) as exc:
        return jsonify({"error": "Sensor Fusion Error", "message": str(exc)}), 400

    return jsonify({"status": "fused", **result}), 200
