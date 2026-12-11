"""
Configuration settings for the IntelliNav AI Flask application.

This module separates settings by environment (development, testing, production)
and defines shared paths for datasets, uploaded files, and saved ML models.
"""

from pathlib import Path
import os

# Base directory of the IntelliNav_AI project
BASE_DIR = Path(__file__).resolve().parent


class BaseConfig:
    """Common configuration shared across all environments."""

    # Secret key used by Flask for session signing and flash messages.
    # In production, always override this via the SECRET_KEY environment variable.
    SECRET_KEY = os.environ.get("SECRET_KEY", "intellinav-dev-secret-key-change-me")

    # Project metadata displayed across templates and API responses
    APP_NAME = "IntelliNav AI"
    APP_TAGLINE = "Intelligent Dead Reckoning System for Seamless Navigation"
    APP_VERSION = "0.8.0-phase8"

    # Storage directories
    DATA_DIR = BASE_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    UPLOAD_FOLDER = DATA_DIR / "uploads"
    MODELS_DIR = BASE_DIR / "models"

    # Upload validation defaults (enforced in Phase 2 dataset uploader)
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB upload cap
    ALLOWED_EXTENSIONS = {"csv", "txt", "json"}


class DevelopmentConfig(BaseConfig):
    """Configuration for local development."""

    DEBUG = True
    TESTING = False


class TestingConfig(BaseConfig):
    """Configuration for automated unit and integration tests."""

    DEBUG = False
    TESTING = True
    WTF_CSRF_ENABLED = False


class ProductionConfig(BaseConfig):
    """Configuration for production deployment."""

    DEBUG = False
    TESTING = False


# Lookup map used by the Flask application factory
CONFIG_MAP = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}
