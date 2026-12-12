"""
Dataset upload, inspection, and schema configuration REST API (Phase 2).
"""

from pathlib import Path
from datetime import datetime, timezone
import shutil

from flask import Blueprint, current_app, flash, jsonify, redirect, request, session, url_for
import requests
from werkzeug.utils import secure_filename

from intellinav.dataset_session import DATASET_SESSION_KEY, has_active_dataset_session
from intellinav.services.dataset_loader import (
    DatasetValidationError,
    IOVNBD_SAMPLE_CATALOG,
    inspect_dataset_file,
    list_available_datasets,
    resolve_dataset_path,
    validate_and_save_configuration,
)

dataset_api_bp = Blueprint("dataset_api", __name__, url_prefix="/api/dataset")

_ANALYSIS_ARTIFACTS = (
    ("processed", "preprocessed_imu.csv"),
    ("processed", "preprocessed_imu_meta.json"),
    ("processed", "predicted_speed.csv"),
    ("processed", "predicted_speed_meta.json"),
    ("processed", "speed_test_predictions.csv"),
    ("processed", "dead_reckoning.csv"),
    ("processed", "dead_reckoning_meta.json"),
    ("processed", "ekf_fusion.csv"),
    ("processed", "ekf_fusion_meta.json"),
    ("processed", "map_matched.csv"),
    ("processed", "map_matching_meta.json"),
    ("processed", "performance_report.json"),
    ("models", "speed_model.joblib"),
    ("models", "speed_model_meta.json"),
)


def _archive_previous_analysis() -> None:
    """Move prior derived outputs aside so a new trip cannot inherit stale results."""
    processed_dir = Path(current_app.config["PROCESSED_DATA_DIR"])
    models_dir = Path(current_app.config["MODELS_DIR"])
    existing = [
        (kind, (processed_dir if kind == "processed" else models_dir) / name)
        for kind, name in _ANALYSIS_ARTIFACTS
    ]
    existing = [(kind, path) for kind, path in existing if path.is_file()]
    if not existing:
        return

    archive_name = datetime.now(timezone.utc).strftime("analysis-%Y%m%dT%H%M%S%fZ")
    archive_dir = processed_dir / "history" / archive_name
    for kind, source_path in existing:
        destination_dir = archive_dir / kind
        destination_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source_path), str(destination_dir / source_path.name))


def _get_dirs() -> tuple[Path, Path, Path]:
    """Return configured raw, uploads, and processed directories."""
    return (
        Path(current_app.config["RAW_DATA_DIR"]),
        Path(current_app.config["UPLOAD_FOLDER"]),
        Path(current_app.config["PROCESSED_DATA_DIR"]),
    )


@dataset_api_bp.route("/files", methods=["GET"])
def get_dataset_files():
    """List files in data/raw and data/uploads plus active dataset configuration."""
    raw_dir, uploads_dir, processed_dir = _get_dirs()
    result = list_available_datasets(raw_dir, uploads_dir, processed_dir)
    if not has_active_dataset_session():
        result["active_dataset"] = None
    return jsonify(result), 200


@dataset_api_bp.route("/upload", methods=["POST"])
def upload_dataset_file():
    """
    Validate and save a user-uploaded CSV, TXT, or JSON sensor dataset,
    then immediately inspect its actual schema and preview rows.
    """
    if "file" not in request.files:
        return (
            jsonify(
                {
                    "error": "No File Provided",
                    "message": "Please choose a .csv, .txt, or .json file under the 'file' form field.",
                }
            ),
            400,
        )

    uploaded = request.files["file"]
    if not uploaded or not uploaded.filename:
        return (
            jsonify(
                {
                    "error": "Empty Filename",
                    "message": "No file was selected for upload.",
                }
            ),
            400,
        )

    safe_name = secure_filename(uploaded.filename)
    if not safe_name:
        return (
            jsonify(
                {
                    "error": "Invalid Filename",
                    "message": "Filename contains no valid ASCII characters.",
                }
            ),
            400,
        )

    allowed_exts = current_app.config.get("ALLOWED_EXTENSIONS", {"csv", "txt", "json"})
    ext = Path(safe_name).suffix.lower().lstrip(".")
    if ext not in allowed_exts:
        return (
            jsonify(
                {
                    "error": "Unsupported Format",
                    "message": f"Extension '.{ext}' is not supported. Allowed: {', '.join(sorted(allowed_exts))}.",
                }
            ),
            400,
        )

    _, uploads_dir, _ = _get_dirs()
    uploads_dir.mkdir(parents=True, exist_ok=True)
    target_path = uploads_dir / safe_name

    # Save temporarily and inspect; remove invalid file if parsing fails
    uploaded.save(target_path)
    try:
        inspection = inspect_dataset_file(target_path)
    except DatasetValidationError as exc:
        target_path.unlink(missing_ok=True)
        return jsonify({"error": "Dataset Validation Error", "message": str(exc)}), 400
    except Exception as exc:
        target_path.unlink(missing_ok=True)
        return (
            jsonify(
                {
                    "error": "Inspection Failed",
                    "message": f"Unexpected error while reading uploaded file: {exc}",
                }
            ),
            400,
        )

    inspection["source"] = "uploads"
    return jsonify({"status": "uploaded", "inspection": inspection}), 201


@dataset_api_bp.route("/inspect", methods=["POST"])
def inspect_selected_dataset():
    """Inspect an existing file in data/raw or data/uploads without assuming columns."""
    if not request.is_json:
        return jsonify({"error": "Invalid Content-Type", "message": "Expected application/json."}), 400

    payload = request.get_json(silent=True) or {}
    source = payload.get("source")
    filename = payload.get("filename")

    raw_dir, uploads_dir, _ = _get_dirs()
    try:
        file_path = resolve_dataset_path(source, filename, raw_dir, uploads_dir)
        inspection = inspect_dataset_file(file_path)
    except DatasetValidationError as exc:
        return jsonify({"error": "Dataset Validation Error", "message": str(exc)}), 400

    inspection["source"] = source
    return jsonify({"status": "inspected", "inspection": inspection}), 200


@dataset_api_bp.route("/configure", methods=["POST"])
def configure_active_dataset():
    """Validate and persist a configurable column mapping for a selected dataset file."""
    if not request.is_json:
        return jsonify({"error": "Invalid Content-Type", "message": "Expected application/json."}), 400

    payload = request.get_json(silent=True) or {}
    source = payload.get("source")
    filename = payload.get("filename")
    mapping = payload.get("mapping")
    options = payload.get("options") or {}

    raw_dir, uploads_dir, processed_dir = _get_dirs()
    try:
        file_path = resolve_dataset_path(source, filename, raw_dir, uploads_dir)
        config_record = validate_and_save_configuration(
            file_path=file_path,
            source=source,
            mapping=mapping,
            options=options,
            processed_dir=processed_dir,
        )
    except DatasetValidationError as exc:
        return jsonify({"error": "Configuration Validation Error", "message": str(exc)}), 400

    _archive_previous_analysis()
    session[DATASET_SESSION_KEY] = True
    return jsonify({"status": "configured", "active_dataset": config_record}), 200


@dataset_api_bp.route("/clear-session", methods=("POST",))
def clear_dataset_session():
    """Hide the current trip and analysis results without deleting source data."""
    session.pop(DATASET_SESSION_KEY, None)
    flash("Trip context cleared. Select and configure a dataset to begin a new analysis.", "info")
    return redirect(url_for("pages.home"))


@dataset_api_bp.route("/fetch-iovnbd-sample", methods=["POST"])
def fetch_iovnbd_sample():
    """
    Download one real smartphone CSV trip from onyekpeu/IO-VNBD into data/raw/
    and inspect it immediately.
    """
    if not request.is_json:
        return jsonify({"error": "Invalid Content-Type", "message": "Expected application/json."}), 400

    payload = request.get_json(silent=True) or {}
    filename = payload.get("filename", "S-S3b.csv")
    if filename not in IOVNBD_SAMPLE_CATALOG:
        return (
            jsonify(
                {
                    "error": "Unknown Sample",
                    "message": f"Sample '{filename}' is not in the catalog.",
                    "available": sorted(IOVNBD_SAMPLE_CATALOG.keys()),
                }
            ),
            400,
        )

    raw_dir, _, _ = _get_dirs()
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_path = raw_dir / filename
    sample_url = IOVNBD_SAMPLE_CATALOG[filename]["url"]

    try:
        resp = requests.get(sample_url, stream=True, timeout=60)
        resp.raise_for_status()
        with target_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    handle.write(chunk)
    except requests.RequestException as exc:
        target_path.unlink(missing_ok=True)
        return (
            jsonify(
                {
                    "error": "Download Failed",
                    "message": f"Could not fetch '{filename}' from GitHub IO-VNBD: {exc}",
                }
            ),
            502,
        )

    try:
        inspection = inspect_dataset_file(target_path)
    except DatasetValidationError as exc:
        target_path.unlink(missing_ok=True)
        return jsonify({"error": "Downloaded File Invalid", "message": str(exc)}), 400

    inspection["source"] = "raw"
    return jsonify({"status": "downloaded", "inspection": inspection}), 201
