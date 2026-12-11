"""
Ground-Truth Performance Analysis & Benchmarking REST API (Phase 8).
"""

from pathlib import Path
from flask import Blueprint, Response, current_app, jsonify, request

from intellinav.services.evaluator import (
    EvaluationError,
    compute_performance_report,
    export_performance_csv,
    load_performance_status,
)

performance_api_bp = Blueprint("performance_api", __name__, url_prefix="/api/performance")


@performance_api_bp.route("/status", methods=["GET"])
def get_performance_status():
    """Return pipeline stage readiness and saved ground-truth performance report."""
    processed_dir = Path(current_app.config["PROCESSED_DATA_DIR"])
    models_dir = Path(current_app.config["MODELS_DIR"])
    return jsonify(load_performance_status(processed_dir, models_dir)), 200


@performance_api_bp.route("/evaluate", methods=["POST"])
def evaluate_performance_endpoint():
    """Compute ground-truth performance report and optional outage duration sweep."""
    if not request.is_json:
        return jsonify({"error": "Invalid Content-Type", "message": "Expected application/json."}), 400

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Malformed JSON", "message": "Request body must be a JSON object."}), 400

    processed_dir = Path(current_app.config["PROCESSED_DATA_DIR"])
    models_dir = Path(current_app.config["MODELS_DIR"])
    try:
        compute_performance_report(
            processed_dir=processed_dir,
            models_dir=models_dir,
            options=payload,
        )
        result = load_performance_status(processed_dir, models_dir)
    except (EvaluationError, ValueError, TypeError) as exc:
        return jsonify({"error": "Evaluation Error", "message": str(exc)}), 400

    return jsonify({"status": "evaluated", **result}), 200


@performance_api_bp.route("/export", methods=["GET"])
def export_performance_endpoint():
    """Download the generated benchmark report as JSON or CSV."""
    processed_dir = Path(current_app.config["PROCESSED_DATA_DIR"])
    models_dir = Path(current_app.config["MODELS_DIR"])
    status = load_performance_status(processed_dir, models_dir)
    report = status.get("report")
    if not report:
        return (
            jsonify(
                {
                    "error": "Report Not Found",
                    "message": "Generate a ground-truth performance report before exporting.",
                }
            ),
            404,
        )

    fmt = str(request.args.get("format", "json")).strip().lower()
    if fmt == "csv":
        csv_text = export_performance_csv(report)
        return Response(
            csv_text,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=intellinav_benchmark_report.csv"},
        )
    if fmt == "json":
        return Response(
            (processed_dir / "performance_report.json").read_text(encoding="utf-8"),
            mimetype="application/json",
            headers={"Content-Disposition": "attachment; filename=intellinav_benchmark_report.json"},
        )

    return (
        jsonify(
            {
                "error": "Validation Error",
                "message": "Unsupported export format. Use 'json' or 'csv'.",
            }
        ),
        400,
    )
