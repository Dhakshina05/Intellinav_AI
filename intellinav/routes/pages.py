"""
Web page routes and navigation metadata for IntelliNav AI.

Defines the 10 primary website pages requested for the system. In Phase 1,
every route renders a working template within the unified responsive layout,
clearly indicating whether the underlying pipeline module is active or
scheduled for an upcoming implementation phase.
"""

import json
from pathlib import Path
from flask import Blueprint, current_app, render_template
from intellinav.dataset_session import has_active_dataset_session
from intellinav.services.dataset_loader import load_active_dataset_config

pages_bp = Blueprint("pages", __name__)

# Single source of truth for sidebar navigation, dashboard cards, and API module metadata
NAV_ITEMS = [
    {
        "id": "home",
        "endpoint": "pages.home",
        "path": "/",
        "title": "Home",
        "short_title": "Home",
        "icon": "bi-house-door",
        "phase": 1,
        "status": "Active (Phase 1)",
        "is_ready": True,
        "summary": "Project overview, system architecture, and implementation roadmap.",
    },
    {
        "id": "dashboard",
        "endpoint": "pages.dashboard",
        "path": "/dashboard",
        "title": "Navigation Dashboard",
        "short_title": "Dashboard",
        "icon": "bi-speedometer2",
        "phase": 1,
        "status": "Shell Ready (Phase 1)",
        "is_ready": True,
        "summary": "Unified monitoring workspace for GNSS status, navigation mode, and telemetry.",
    },
    {
        "id": "dataset",
        "endpoint": "pages.dataset",
        "path": "/dataset",
        "title": "Dataset Upload & Inspection",
        "short_title": "Dataset",
        "icon": "bi-folder2-open",
        "phase": 2,
        "status": "Active (Phase 2)",
        "is_ready": True,
        "summary": "Inspect IO-VNBD trip files, validate schemas, and upload custom sensor logs.",
    },
    {
        "id": "imu_monitoring",
        "endpoint": "pages.imu_monitoring",
        "path": "/imu-monitoring",
        "title": "IMU Sensor Monitoring",
        "short_title": "IMU Sensors",
        "icon": "bi-activity",
        "phase": 3,
        "status": "Active (Phase 3)",
        "is_ready": True,
        "summary": "Visualize raw vs. denoised accelerometer and gyroscope streams and orientation alignment.",
    },
    {
        "id": "speed_prediction",
        "endpoint": "pages.speed_prediction",
        "path": "/speed-prediction",
        "title": "AI Speed Prediction",
        "short_title": "AI Speed",
        "icon": "bi-cpu",
        "phase": 4,
        "status": "Active (Phase 4)",
        "is_ready": True,
        "summary": "Train and evaluate Scikit-learn speed estimators using IMU-only outage features.",
    },
    {
        "id": "dead_reckoning",
        "endpoint": "pages.dead_reckoning",
        "path": "/dead-reckoning",
        "title": "Dead Reckoning",
        "short_title": "Dead Reckoning",
        "icon": "bi-compass",
        "phase": 5,
        "status": "Active (Phase 5)",
        "is_ready": True,
        "summary": "Estimate vehicle trajectory during simulated GNSS outages using inertial propagation.",
    },
    {
        "id": "sensor_fusion",
        "endpoint": "pages.sensor_fusion",
        "path": "/sensor-fusion",
        "title": "GNSS & INS Sensor Fusion",
        "short_title": "Sensor Fusion",
        "icon": "bi-diagram-3",
        "phase": 6,
        "status": "Active (Phase 6)",
        "is_ready": True,
        "summary": "Fuse GNSS fixes and inertial dead reckoning with an Extended Kalman Filter (EKF).",
    },
    {
        "id": "map_matching",
        "endpoint": "pages.map_matching",
        "path": "/map-matching",
        "title": "OpenStreetMap Map Matching",
        "short_title": "Map Matching",
        "icon": "bi-geo-alt",
        "phase": 7,
        "status": "Active (Phase 7)",
        "is_ready": True,
        "summary": "Project estimated trajectories onto OpenStreetMap road networks via Leaflet.",
    },
    {
        "id": "performance",
        "endpoint": "pages.performance",
        "path": "/performance",
        "title": "Performance Analysis",
        "short_title": "Performance",
        "icon": "bi-bar-chart-line",
        "phase": 8,
        "status": "Active (Phase 8)",
        "is_ready": True,
        "summary": "Measure RMSE, MAE, outage drift, and recovery error against ground truth.",
    },
    {
        "id": "edge_engine",
        "endpoint": "pages.edge_engine",
        "path": "/edge-engine",
        "title": "AI Edge Engine",
        "short_title": "Edge Engine",
        "icon": "bi-cpu",
        "phase": 9,
        "status": "Active (v2 engine)",
        "is_ready": True,
        "summary": "Run the streaming AI dead-reckoning engine on any trip with a simulated GNSS blackout.",
    },
    {
        "id": "calibration_ai",
        "endpoint": "pages.calibration_ai",
        "path": "/calibration-ai",
        "title": "Calibration & AI Fusion",
        "short_title": "Calibration & AI",
        "icon": "bi-sliders",
        "phase": 9,
        "status": "Active (v2 engine)",
        "is_ready": True,
        "summary": "Watch the engine learn the phone mounting and see what the AI models output, second by second.",
    },
    {
        "id": "benchmark",
        "endpoint": "pages.benchmark",
        "path": "/benchmark",
        "title": "Outage Benchmark",
        "short_title": "Benchmark",
        "icon": "bi-clipboard-data",
        "phase": 9,
        "status": "Active (v2 engine)",
        "is_ready": True,
        "summary": "Held-out test-trip results against the SIH drift targets, with ablations.",
    },
    {
        "id": "downloads",
        "endpoint": "pages.downloads",
        "path": "/downloads",
        "title": "Downloads",
        "short_title": "Downloads",
        "icon": "bi-download",
        "phase": 9,
        "status": "Active (v2 engine)",
        "is_ready": True,
        "summary": "Android app, AI models (ONNX/JSON) and benchmark data.",
    },
    {
        "id": "about",
        "endpoint": "pages.about",
        "path": "/about",
        "title": "About Project",
        "short_title": "About",
        "icon": "bi-info-circle",
        "phase": 1,
        "status": "Active (Phase 1)",
        "is_ready": True,
        "summary": "Academic objectives, scientific methodology, IO-VNBD attribution, and tech stack.",
    },
]


def _get_nav_item(item_id: str) -> dict:
    """Return metadata dictionary for a navigation item by id."""
    for item in NAV_ITEMS:
        if item["id"] == item_id:
            return item
    return {}


def _load_json_if_exists(path: Path):
    """Safely load a JSON status file if it exists."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@pages_bp.route("/")
def home():
    """Render Page 1: Home page."""
    processed_dir = Path(current_app.config["PROCESSED_DATA_DIR"])
    models_dir = Path(current_app.config["MODELS_DIR"])
    dataset_active = has_active_dataset_session()
    active_dataset = load_active_dataset_config(processed_dir) if dataset_active else None
    speed_model_meta = (
        _load_json_if_exists(models_dir / "speed_model_meta.json") if dataset_active else None
    )
    return render_template(
        "pages/home.html",
        active_page="home",
        page_meta=_get_nav_item("home"),
        active_dataset=active_dataset,
        speed_model_meta=speed_model_meta,
    )


@pages_bp.route("/dashboard")
def dashboard():
    """Render Page 2: Navigation dashboard."""
    processed_dir = Path(current_app.config["PROCESSED_DATA_DIR"])
    models_dir = Path(current_app.config["MODELS_DIR"])
    dataset_active = has_active_dataset_session()
    active_dataset = load_active_dataset_config(processed_dir) if dataset_active else None
    speed_model_meta = (
        _load_json_if_exists(models_dir / "speed_model_meta.json") if dataset_active else None
    )
    predicted_speed_meta = (
        _load_json_if_exists(processed_dir / "predicted_speed_meta.json") if dataset_active else None
    )
    dr_meta = _load_json_if_exists(processed_dir / "dead_reckoning_meta.json") if dataset_active else None
    fusion_meta = _load_json_if_exists(processed_dir / "ekf_fusion_meta.json") if dataset_active else None
    mm_meta = _load_json_if_exists(processed_dir / "map_matching_meta.json") if dataset_active else None
    perf_meta = _load_json_if_exists(processed_dir / "performance_report.json") if dataset_active else None
    return render_template(
        "pages/dashboard.html",
        active_page="dashboard",
        page_meta=_get_nav_item("dashboard"),
        active_dataset=active_dataset,
        speed_model_meta=speed_model_meta,
        predicted_speed_meta=predicted_speed_meta,
        dr_meta=dr_meta,
        fusion_meta=fusion_meta,
        mm_meta=mm_meta,
        perf_meta=perf_meta,
    )


@pages_bp.route("/dataset")
def dataset():
    """Render Page 3: Dataset upload and inspection."""
    return render_template(
        "pages/dataset.html",
        active_page="dataset",
        page_meta=_get_nav_item("dataset"),
    )


@pages_bp.route("/imu-monitoring")
def imu_monitoring():
    """Render Page 4: IMU sensor monitoring."""
    return render_template(
        "pages/imu_monitoring.html",
        active_page="imu_monitoring",
        page_meta=_get_nav_item("imu_monitoring"),
    )


@pages_bp.route("/speed-prediction")
def speed_prediction():
    """Render Page 5: AI-based speed prediction."""
    return render_template(
        "pages/speed_prediction.html",
        active_page="speed_prediction",
        page_meta=_get_nav_item("speed_prediction"),
    )


@pages_bp.route("/dead-reckoning")
def dead_reckoning():
    """Render Page 6: Dead reckoning."""
    return render_template(
        "pages/dead_reckoning.html",
        active_page="dead_reckoning",
        page_meta=_get_nav_item("dead_reckoning"),
    )


@pages_bp.route("/sensor-fusion")
def sensor_fusion():
    """Render Page 7: GNSS and INS sensor fusion."""
    return render_template(
        "pages/sensor_fusion.html",
        active_page="sensor_fusion",
        page_meta=_get_nav_item("sensor_fusion"),
    )


@pages_bp.route("/map-matching")
def map_matching():
    """Render Page 8: OpenStreetMap map matching."""
    return render_template(
        "pages/map_matching.html",
        active_page="map_matching",
        page_meta=_get_nav_item("map_matching"),
    )


@pages_bp.route("/performance")
def performance():
    """Render Page 9: Performance analysis."""
    return render_template(
        "pages/performance.html",
        active_page="performance",
        page_meta=_get_nav_item("performance"),
    )


@pages_bp.route("/about")
def about():
    """Render Page 10: About project."""
    return render_template(
        "pages/about.html",
        active_page="about",
        page_meta=_get_nav_item("about"),
    )


@pages_bp.route("/edge-engine")
def edge_engine():
    """AI edge engine: run idr_engine live on a trip."""
    return render_template("pages/edge_engine.html", active_page="edge_engine", page_meta=_get_nav_item("edge_engine"))


@pages_bp.route("/calibration-ai")
def calibration_ai():
    """Online calibration and AI model outputs on a real trip."""
    return render_template("pages/calibration_ai.html", active_page="calibration_ai",
                           page_meta=_get_nav_item("calibration_ai"))


@pages_bp.route("/benchmark")
def benchmark():
    """Outage benchmark results generated by `idr bench`."""
    import csv
    root = Path(__file__).resolve().parents[2] / "results"
    metrics = _load_json_if_exists(root / "metrics.json")
    rows, per_trip, throughput = [], [], _load_json_if_exists(root / "throughput.json")
    if (root / "summary.csv").is_file():
        rows = list(csv.DictReader((root / "summary.csv").open()))
    if (root / "per_trip.csv").is_file():
        per_trip = list(csv.DictReader((root / "per_trip.csv").open()))
    return render_template("pages/benchmark.html", active_page="benchmark", page_meta=_get_nav_item("benchmark"),
                           metrics=metrics, rows=rows, per_trip=per_trip, throughput=throughput)


@pages_bp.route("/downloads")
def downloads():
    from intellinav.routes.engine_api import available_downloads
    return render_template("pages/downloads.html", active_page="downloads", page_meta=_get_nav_item("downloads"),
                           files=available_downloads())
