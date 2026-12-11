"""
Flask application factory and error handling setup for IntelliNav AI.
"""

from pathlib import Path
from flask import Flask, jsonify, render_template, request

from config import CONFIG_MAP
from intellinav.routes import (
    api_bp,
    dataset_api_bp,
    dead_reckoning_api_bp,
    fusion_api_bp,
    imu_api_bp,
    map_matching_api_bp,
    pages_bp,
    performance_api_bp,
    speed_api_bp,
)
from intellinav.routes.pages import NAV_ITEMS


def _ensure_required_directories(app: Flask) -> None:
    """Create required local storage folders if they do not already exist."""
    dir_keys = ("DATA_DIR", "RAW_DATA_DIR", "PROCESSED_DATA_DIR", "UPLOAD_FOLDER", "MODELS_DIR")
    for key in dir_keys:
        Path(app.config[key]).mkdir(parents=True, exist_ok=True)


def _wants_json_response() -> bool:
    """Return True if the request targets an API route or prefers JSON."""
    return request.path.startswith("/api/")


def _register_error_handlers(app: Flask) -> None:
    """Register structured JSON and HTML error handlers."""

    @app.errorhandler(400)
    def handle_bad_request(error):
        if _wants_json_response():
            return jsonify({"error": "Bad Request", "message": str(error.description)}), 400
        return (
            render_template(
                "errors/500.html",
                error_code=400,
                error_title="Bad Request",
                error_message=str(error.description),
            ),
            400,
        )

    @app.errorhandler(404)
    def handle_not_found(error):
        if _wants_json_response():
            return (
                jsonify(
                    {
                        "error": "Not Found",
                        "message": f"The requested endpoint '{request.path}' does not exist.",
                    }
                ),
                404,
            )
        return render_template("errors/404.html", requested_path=request.path), 404

    @app.errorhandler(413)
    def handle_payload_too_large(error):
        max_mb = app.config.get("MAX_CONTENT_LENGTH", 0) // (1024 * 1024)
        message = f"Uploaded file exceeds the maximum allowed limit of {max_mb} MB."
        if _wants_json_response():
            return jsonify({"error": "Payload Too Large", "message": message}), 413
        return (
            render_template(
                "errors/500.html",
                error_code=413,
                error_title="File Too Large",
                error_message=message,
            ),
            413,
        )

    @app.errorhandler(500)
    def handle_internal_error(error):
        if _wants_json_response():
            return (
                jsonify(
                    {
                        "error": "Internal Server Error",
                        "message": "An unexpected server error occurred.",
                    }
                ),
                500,
            )
        return (
            render_template(
                "errors/500.html",
                error_code=500,
                error_title="Internal Server Error",
                error_message="An unexpected error occurred on the server. Please try again.",
            ),
            500,
        )


def create_app(config_name: str = "development") -> Flask:
    """
    Create and configure an instance of the IntelliNav AI Flask application.

    Parameters
    ----------
    config_name : str
        One of 'development', 'testing', or 'production'.
    """
    if config_name not in CONFIG_MAP:
        valid_options = ", ".join(sorted(CONFIG_MAP.keys()))
        raise ValueError(
            f"Unknown config_name '{config_name}'. Expected one of: {valid_options}."
        )

    app = Flask(__name__, instance_relative_config=False)
    app.config.from_object(CONFIG_MAP[config_name])

    # Ensure data/ and models/ directories exist before handling requests
    _ensure_required_directories(app)

    # Register web and API blueprints
    app.register_blueprint(pages_bp)
    app.register_blueprint(api_bp)
    app.register_blueprint(dataset_api_bp)
    app.register_blueprint(imu_api_bp)
    app.register_blueprint(speed_api_bp)
    app.register_blueprint(dead_reckoning_api_bp)
    app.register_blueprint(fusion_api_bp)
    app.register_blueprint(map_matching_api_bp)
    app.register_blueprint(performance_api_bp)

    # Share navigation metadata & app info across all Jinja2 templates
    @app.context_processor
    def inject_global_context():
        return {
            "app_name": app.config["APP_NAME"],
            "app_tagline": app.config["APP_TAGLINE"],
            "app_version": app.config["APP_VERSION"],
            "nav_items": NAV_ITEMS,
        }

    _register_error_handlers(app)
    return app
