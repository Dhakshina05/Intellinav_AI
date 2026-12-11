"""
OpenStreetMap Road-Network Map Matching REST API (Phase 7).
"""

from pathlib import Path
from flask import Blueprint, current_app, jsonify, request

from intellinav.services.map_matching import (
    MapMatchingError,
    load_map_matching_status_and_series,
    run_map_matching,
)

map_matching_api_bp = Blueprint("map_matching_api", __name__, url_prefix="/api/map-matching")


@map_matching_api_bp.route("/status", methods=["GET"])
def get_map_matching_status():
    """Return Phase 7 prerequisites, cached OSM roads, and saved map-matched series."""
    processed_dir = Path(current_app.config["PROCESSED_DATA_DIR"])
    return jsonify(load_map_matching_status_and_series(processed_dir)), 200


@map_matching_api_bp.route("/run", methods=["POST"])
def run_map_matching_endpoint():
    """Validate map-matching options, query OSM Overpass roads, and run Viterbi matching."""
    if not request.is_json:
        return jsonify({"error": "Invalid Content-Type", "message": "Expected application/json."}), 400

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Malformed JSON", "message": "Request body must be a JSON object."}), 400

    processed_dir = Path(current_app.config["PROCESSED_DATA_DIR"])
    try:
        run_map_matching(processed_dir=processed_dir, options=payload)
        result = load_map_matching_status_and_series(processed_dir)
    except (MapMatchingError, ValueError, TypeError) as exc:
        return jsonify({"error": "Map Matching Error", "message": str(exc)}), 400

    return jsonify({"status": "matched", **result}), 200
