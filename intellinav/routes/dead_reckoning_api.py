"""
Inertial Dead Reckoning REST API (Phase 5).
"""

from pathlib import Path
from flask import Blueprint, current_app, jsonify, request

from intellinav.services.dead_reckoning import (
    DeadReckoningError,
    load_dead_reckoning_status_and_series,
    run_dead_reckoning,
)

dead_reckoning_api_bp = Blueprint("dead_reckoning_api", __name__, url_prefix="/api/dead-reckoning")


@dead_reckoning_api_bp.route("/status", methods=["GET"])
def get_dead_reckoning_status():
    """Return prerequisite readiness, trip duration bounds, and saved DR results."""
    processed_dir = Path(current_app.config["PROCESSED_DATA_DIR"])
    return jsonify(load_dead_reckoning_status_and_series(processed_dir)), 200


@dead_reckoning_api_bp.route("/run", methods=["POST"])
def run_dead_reckoning_endpoint():
    """Run inertial dead reckoning propagation over a validated GNSS outage window."""
    if not request.is_json:
        return jsonify({"error": "Invalid Content-Type", "message": "Expected application/json."}), 400

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Malformed JSON", "message": "Request body must be a JSON object."}), 400

    processed_dir = Path(current_app.config["PROCESSED_DATA_DIR"])
    try:
        run_dead_reckoning(processed_dir=processed_dir, options=payload)
        result = load_dead_reckoning_status_and_series(processed_dir)
    except (DeadReckoningError, ValueError, TypeError) as exc:
        return jsonify({"error": "Dead Reckoning Error", "message": str(exc)}), 400

    return jsonify({"status": "completed", **result}), 200
