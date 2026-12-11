"""
REST API routes for IntelliNav AI.

Phase 1 provides system health diagnostics, module readiness metadata,
and validated configuration checks so the frontend can communicate cleanly
with the Flask backend without fabricating any ML or sensor results.
"""

from datetime import datetime, timezone
import importlib.util
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request
from intellinav.routes.pages import NAV_ITEMS
from intellinav.services.dataset_loader import load_active_dataset_config

api_bp = Blueprint("api", __name__, url_prefix="/api")

# Libraries inspected dynamically so readiness reports reflect the real environment
TRACKED_LIBRARIES = ("flask", "numpy", "pandas", "scipy", "sklearn", "joblib", "requests")


def _check_directory_status(path_value) -> dict:
    """Inspect whether a configured storage directory exists and is writable."""
    directory = Path(path_value)
    exists = directory.is_dir()
    writable = False
    if exists:
        try:
            probe_file = directory / ".write_probe"
            probe_file.touch(exist_ok=True)
            probe_file.unlink(missing_ok=True)
            writable = True
        except OSError:
            writable = False
    return {
        "path": str(directory),
        "exists": exists,
        "writable": writable,
    }


def _check_installed_libraries() -> dict:
    """Return real availability of core scientific and web libraries."""
    return {
        pkg: (importlib.util.find_spec(pkg) is not None)
        for pkg in TRACKED_LIBRARIES
    }


@api_bp.route("/health", methods=["GET"])
def health_check():
    """Return live backend health, environment readiness, and storage checks."""
    directories = {
        "raw_data": _check_directory_status(current_app.config["RAW_DATA_DIR"]),
        "processed_data": _check_directory_status(current_app.config["PROCESSED_DATA_DIR"]),
        "uploads": _check_directory_status(current_app.config["UPLOAD_FOLDER"]),
        "models": _check_directory_status(current_app.config["MODELS_DIR"]),
    }
    all_dirs_ok = all(item["exists"] and item["writable"] for item in directories.values())

    active_dataset = load_active_dataset_config(current_app.config["PROCESSED_DATA_DIR"])

    return jsonify(
        {
            "status": "ok" if all_dirs_ok else "degraded",
            "app_name": current_app.config["APP_NAME"],
            "version": current_app.config["APP_VERSION"],
            "phase": 8,
            "active_dataset": (
                {
                    "filename": active_dataset["filename"],
                    "source": active_dataset["source"],
                    "row_count": active_dataset["row_count"],
                    "trip_count": active_dataset["trip_count"],
                }
                if active_dataset
                else None
            ),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "directories": directories,
            "libraries": _check_installed_libraries(),
        }
    ), 200


@api_bp.route("/modules", methods=["GET"])
def list_modules():
    """Return metadata and readiness status for all 10 website modules."""
    ready_count = sum(1 for item in NAV_ITEMS if item["is_ready"])
    return jsonify(
        {
            "total_modules": len(NAV_ITEMS),
            "ready_modules": ready_count,
            "modules": NAV_ITEMS,
        }
    ), 200


@api_bp.route("/system/validate-request", methods=["POST"])
def validate_system_request():
    """
    Validate a JSON diagnostic payload from the frontend.

    Demonstrates strict request validation and helpful error messages for
    Phase 1 before dataset upload and model endpoints are introduced in Phase 2+.
    """
    if not request.is_json:
        return (
            jsonify(
                {
                    "error": "Invalid Content-Type",
                    "message": "Request body must use application/json.",
                }
            ),
            400,
        )

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return (
            jsonify(
                {
                    "error": "Malformed JSON",
                    "message": "Could not parse a valid JSON object from the request body.",
                }
            ),
            400,
        )

    target_module = payload.get("module_id")
    valid_ids = {item["id"] for item in NAV_ITEMS}
    if not target_module or not isinstance(target_module, str):
        return (
            jsonify(
                {
                    "error": "Validation Error",
                    "message": "Field 'module_id' is required and must be a non-empty string.",
                    "valid_module_ids": sorted(valid_ids),
                }
            ),
            400,
        )

    if target_module not in valid_ids:
        return (
            jsonify(
                {
                    "error": "Unknown Module",
                    "message": f"Module '{target_module}' is not registered in IntelliNav AI.",
                    "valid_module_ids": sorted(valid_ids),
                }
            ),
            404,
        )

    matched = next(item for item in NAV_ITEMS if item["id"] == target_module)
    return jsonify(
        {
            "status": "validated",
            "module": matched,
            "note": (
                "Module is active in Phase 1."
                if matched["is_ready"]
                else f"Module UI shell is ready; processing logic is scheduled for Phase {matched['phase']}."
            ),
        }
    ), 200
