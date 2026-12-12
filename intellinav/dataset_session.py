"""Helpers for tracking the dataset selected in the current browser session."""

from flask import session


DATASET_SESSION_KEY = "intellinav_dataset_active"


def has_active_dataset_session() -> bool:
    """Return whether a dataset has been configured in the current session."""
    return session.get(DATASET_SESSION_KEY) is True
