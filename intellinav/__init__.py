"""
Flask application factory and error handling setup for IntelliNav AI.
"""

from pathlib import Path
import secrets

from flask import Flask, abort, jsonify, redirect, render_template, request, session, url_for

from config import CONFIG_MAP
from intellinav.dataset_session import has_active_dataset_session
from intellinav.routes import (
    api_bp,
    auth_bp,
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

    @app.errorhandler(403)
    def handle_forbidden(error):
        message = "The request was rejected. Refresh the page and try again."
        if _wants_json_response():
            return jsonify({"error": "Forbidden", "message": message}), 403
        return (
            render_template(
                "errors/500.html",
                error_code=403,
                error_title="Request Rejected",
                error_message=message,
            ),
            403,
        )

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

    if app.config["AUTH_ENABLED"]:
        secret_key = app.config.get("SECRET_KEY")
        if not isinstance(secret_key, str) or len(secret_key) < 32:
            raise RuntimeError(
                "Set SECRET_KEY to a random value of at least 32 characters before starting IntelliNav AI."
            )
        if not app.config.get("ADMIN_USERNAME") or not app.config.get("ADMIN_PASSWORD_HASH"):
            raise RuntimeError(
                "Set ADMIN_USERNAME and ADMIN_PASSWORD_HASH before starting IntelliNav AI."
            )
        password_hash = app.config["ADMIN_PASSWORD_HASH"]
        hash_parts = str(password_hash).split("$")
        if (
            len(hash_parts) != 3
            or not hash_parts[0].startswith(("scrypt:", "pbkdf2:"))
            or not hash_parts[1]
            or not hash_parts[2]
        ):
            raise RuntimeError(
                "ADMIN_PASSWORD_HASH must be generated with werkzeug.security.generate_password_hash."
            )

    # Ensure data/ and models/ directories exist before handling requests
    _ensure_required_directories(app)

    # Register web and API blueprints
    app.register_blueprint(auth_bp)
    app.register_blueprint(pages_bp)
    app.register_blueprint(api_bp)
    app.register_blueprint(dataset_api_bp)
    app.register_blueprint(imu_api_bp)
    app.register_blueprint(speed_api_bp)
    app.register_blueprint(dead_reckoning_api_bp)
    app.register_blueprint(fusion_api_bp)
    app.register_blueprint(map_matching_api_bp)
    app.register_blueprint(performance_api_bp)
    from intellinav.routes.engine_api import engine_api_bp
    app.register_blueprint(engine_api_bp)

    @app.before_request
    def enforce_admin_authentication_and_csrf():
        if request.endpoint == "static":
            return None

        if app.config["AUTH_ENABLED"]:
            authenticated = (
                session.get("admin_authenticated") is True
                and session.get("admin_username") == app.config["ADMIN_USERNAME"]
            )
            if request.endpoint == "auth.login" and authenticated:
                return redirect(url_for("pages.home"))
            if request.endpoint != "auth.login" and not authenticated:
                if request.path.startswith("/api/"):
                    return jsonify({"error": "Unauthorized", "message": "Sign in to continue."}), 401
                return redirect(url_for("auth.login"))

            if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
                expected_token = session.get("csrf_token")
                supplied_token = request.headers.get("X-CSRF-Token")
                if supplied_token is None and request.endpoint in {
                    "auth.login",
                    "auth.logout",
                    "dataset_api.clear_dataset_session",
                }:
                    supplied_token = request.form.get("csrf_token")
                if (
                    not isinstance(expected_token, str)
                    or not isinstance(supplied_token, str)
                    or not secrets.compare_digest(
                        expected_token.encode("utf-8"), supplied_token.encode("utf-8")
                    )
                ):
                    if request.path.startswith("/api/"):
                        return jsonify(
                            {"error": "Forbidden", "message": "A valid CSRF token is required."}
                        ), 403
                    abort(403)

        if request.path.startswith("/api/"):
            public_api_paths = {
                "/api/health",
                "/api/modules",
                "/api/system/validate-request",
            }
            if (
                request.endpoint is not None
                and request.path not in public_api_paths
                and not request.path.startswith(("/api/dataset/", "/api/engine/"))
                and not has_active_dataset_session()
            ):
                return jsonify(
                    {
                        "error": "Dataset Required",
                        "message": "Select and configure a dataset before viewing or running trip analysis.",
                    }
                ), 409

        return None

    @app.after_request
    def prevent_authenticated_response_caching(response):
        if request.endpoint == "static":
            if request.args.get("v"):
                response.headers["Cache-Control"] = (
                    "public, max-age=31536000, immutable"
                )
            return response

        if app.config["AUTH_ENABLED"]:
            response.headers["Cache-Control"] = "no-store"
        return response

    # Share navigation metadata & app info across all Jinja2 templates
    @app.context_processor
    def inject_global_context():
        return {
            "app_name": app.config["APP_NAME"],
            "app_tagline": app.config["APP_TAGLINE"],
            "app_version": app.config["APP_VERSION"],
            "nav_items": NAV_ITEMS,
            "auth_enabled": app.config["AUTH_ENABLED"],
            "dataset_active": has_active_dataset_session(),
            "csrf_token": _get_csrf_token,
        }

    _register_error_handlers(app)
    return app


def _get_csrf_token() -> str:
    """Return a per-session CSRF token, creating one on first render."""
    token = session.get("csrf_token")
    if not isinstance(token, str):
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token
