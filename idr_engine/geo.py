"""Local tangent-plane (East-North) projection helpers.

Equirectangular projection around a reference point. Error is < 0.1 % within
~50 km of the origin, which covers every IO-VNBD trip and any single drive.
"""

from __future__ import annotations

import math

import numpy as np

EARTH_RADIUS_M = 6_371_000.0


def latlon_to_enu(lat, lon, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 degrees to local East/North metres around (lat0, lon0)."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    east = np.radians(lon - lon0) * EARTH_RADIUS_M * math.cos(math.radians(lat0))
    north = np.radians(lat - lat0) * EARTH_RADIUS_M
    return east, north


def enu_to_latlon(east, north, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`latlon_to_enu`."""
    east = np.asarray(east, dtype=float)
    north = np.asarray(north, dtype=float)
    lat = lat0 + np.degrees(north / EARTH_RADIUS_M)
    lon = lon0 + np.degrees(east / (EARTH_RADIUS_M * max(1e-9, math.cos(math.radians(lat0)))))
    return lat, lon


def wrap_pi(angle):
    """Wrap an angle (scalar or array, radians) to [-pi, pi)."""
    return (np.asarray(angle) + math.pi) % (2.0 * math.pi) - math.pi


def compass_deg_to_enu_rad(course_deg):
    """Convert a compass course (0 = North, clockwise) to an ENU heading (0 = East, CCW)."""
    return wrap_pi(np.radians(90.0 - np.asarray(course_deg, dtype=float)))


def enu_rad_to_compass_deg(heading_rad):
    """Convert an ENU heading (0 = East, CCW) to a compass course in [0, 360)."""
    return (90.0 - np.degrees(np.asarray(heading_rad, dtype=float))) % 360.0
