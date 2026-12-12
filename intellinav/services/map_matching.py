"""
OpenStreetMap Road-Network Map Matching Service (Phase 7).

Fetches real drivable road geometries from the OpenStreetMap Overpass API for
the trajectory bounding box, projects them into the local ENU tangent frame,
and runs a heading-aware Hidden Markov Model (Viterbi) map matcher to snap
EKF-fused (or Pure Dead Reckoning) coordinates onto plausible road segments.

Scientific safeguards:
1. Never fabricates OSM roads or map-matched paths when Overpass is unreachable
   or returns empty road geometries.
2. Enforces max_snap_distance_m so off-road points are flagged as unmatched
   rather than distorted onto distant roads.
3. Reference GNSS coordinates are used strictly post-hoc for accuracy evaluation
   (never as inputs to the map-matching solver).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from intellinav.services.dead_reckoning import enu_to_latlon, latlon_to_enu

OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)

DRIVABLE_HIGHWAY_REGEX = (
    "^(motorway|trunk|primary|secondary|tertiary|residential|unclassified|service)$"
)


class MapMatchingError(ValueError):
    """Raised when map matching prerequisites, parameters, or OSM queries fail."""


def _angle_diff_rad(a: float, b: float) -> float:
    """Return smallest unsigned angle difference in [0, pi]."""
    diff = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return abs(diff)


def _compute_bbox(lats: np.ndarray, lons: np.ndarray, padding_m: float) -> dict[str, float]:
    """Compute WGS84 bounding box (south, west, north, east) rejecting NaN and zero coordinates."""
    valid = (
        np.isfinite(lats)
        & np.isfinite(lons)
        & (np.abs(lats) > 1e-9)
        & (np.abs(lons) > 1e-9)
        & (lats >= -90.0)
        & (lats <= 90.0)
        & (lons >= -180.0)
        & (lons <= 180.0)
    )
    if not np.any(valid):
        raise MapMatchingError(
            "Trajectory contains no valid non-zero finite latitude/longitude coordinates."
        )

    min_lat = float(np.min(lats[valid]))
    max_lat = float(np.max(lats[valid]))
    min_lon = float(np.min(lons[valid]))
    max_lon = float(np.max(lons[valid]))

    mid_lat = 0.5 * (min_lat + max_lat)
    dlat = math.degrees(padding_m / 6378137.0)
    cos_lat = max(0.1, math.cos(math.radians(mid_lat)))
    dlon = math.degrees(padding_m / (6378137.0 * cos_lat))

    south = round(max(-90.0, min_lat - dlat), 6)
    west = round(max(-180.0, min_lon - dlon), 6)
    north = round(min(90.0, max_lat + dlat), 6)
    east = round(min(180.0, max_lon + dlon), 6)

    if not (south < north and west < east):
        raise MapMatchingError("Computed OSM bounding box is degenerate or invalid.")

    return {
        "south": south,
        "west": west,
        "north": north,
        "east": east,
    }


def _bbox_covers(outer: dict[str, Any] | None, inner: dict[str, float]) -> bool:
    """Return True if a cached OSM bounding box fully encloses the requested bbox."""
    if not isinstance(outer, dict):
        return False
    try:
        return (
            float(outer["south"]) <= inner["south"]
            and float(outer["west"]) <= inner["west"]
            and float(outer["north"]) >= inner["north"]
            and float(outer["east"]) >= inner["east"]
        )
    except (KeyError, TypeError, ValueError):
        return False


def _parse_overpass_ways(raw_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract clean drivable road ways with geometry from Overpass JSON."""
    elements = raw_json.get("elements")
    if not isinstance(elements, list):
        raise MapMatchingError("Unexpected Overpass API response structure (missing 'elements').")

    ways: list[dict[str, Any]] = []
    for elem in elements:
        if not isinstance(elem, dict) or elem.get("type") != "way":
            continue
        geom = elem.get("geometry")
        if not isinstance(geom, list) or len(geom) < 2:
            continue
        coords: list[list[float]] = []
        for pt in geom:
            if isinstance(pt, dict) and "lat" in pt and "lon" in pt:
                coords.append([float(pt["lat"]), float(pt["lon"])])
        if len(coords) < 2:
            continue
        tags = elem.get("tags") if isinstance(elem.get("tags"), dict) else {}
        ways.append(
            {
                "id": int(elem.get("id", 0)),
                "name": str(tags.get("name") or tags.get("ref") or "Unnamed Road"),
                "highway": str(tags.get("highway") or "road"),
                "oneway": str(tags.get("oneway", "no")).lower() in ("yes", "true", "1"),
                "coords": coords,
            }
        )
    return ways


def _load_cached_ways(cache_path: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None]:
    """Safely load cached Overpass bbox and ways from disk if present."""
    if not cache_path.is_file():
        return None, None
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        ways = cached.get("ways") if isinstance(cached, dict) else None
        if isinstance(ways, list) and len(ways) > 0:
            return cached.get("bbox"), ways
    except (OSError, json.JSONDecodeError):
        return None, None
    return None, None


def _response_snippet(resp: requests.Response, limit: int = 180) -> str:
    """Extract a concise single-line text snippet from an HTTP response for diagnostics."""
    raw = resp.text if isinstance(getattr(resp, "text", None), str) else ""
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        return "<empty response body>"
    return cleaned[:limit] + ("..." if len(cleaned) > limit else "")


def fetch_osm_roads_for_bbox(
    bbox: dict[str, float],
    processed_dir: Path,
    refresh_osm: bool = False,
    max_retries: int = 3,
    backoff_base_sec: float = 1.0,
) -> tuple[list[dict[str, Any]], str]:
    """
    Fetch drivable OSM ways for `bbox` (south, west, north, east) via Overpass API
    with mirror failover, 3 retries + exponential backoff, strict JSON guard before
    calling `.json()`, and local cache fallback if all servers fail.
    """
    cache_path = Path(processed_dir) / "osm_roads.json"
    cached_bbox, cached_ways = _load_cached_ways(cache_path)
    if not refresh_osm and cached_ways and _bbox_covers(cached_bbox, bbox):
        return cached_ways, "overpass_cached"

    query = (
        f"[out:json][timeout:90];\n"
        f"(\n"
        f'  way["highway"~"{DRIVABLE_HIGHWAY_REGEX}"]'
        f'({bbox["south"]},{bbox["west"]},{bbox["north"]},{bbox["east"]});\n'
        f");\n"
        f"out geom;\n"
    )

    headers = {
        "User-Agent": "IntelliNav-AI/0.8 (academic navigation project)",
        "Accept": "application/json",
    }

    mirror_errors: list[str] = []
    ways: list[dict[str, Any]] | None = None

    for endpoint in OVERPASS_URLS:
        endpoint_error = "Unknown Overpass error"
        for attempt in range(max_retries):
            try:
                resp = requests.post(
                    endpoint,
                    data={"data": query},
                    headers=headers,
                    timeout=90,
                )
                snippet = _response_snippet(resp)
                if resp.status_code != 200:
                    endpoint_error = f"{endpoint} HTTP {resp.status_code}: {snippet}"
                else:
                    body_text = (resp.text if isinstance(getattr(resp, "text", None), str) else "").lstrip()
                    if not body_text.startswith("{"):
                        endpoint_error = f"{endpoint} HTTP 200 non-JSON response: {snippet}"
                    else:
                        payload = resp.json()
                        ways = _parse_overpass_ways(payload)
                        break
            except (requests.RequestException, ValueError, MapMatchingError) as exc:
                endpoint_error = f"{endpoint} request error: {exc}"

            if attempt < max_retries - 1:
                time.sleep(backoff_base_sec * (2**attempt))

        if ways is not None:
            break
        mirror_errors.append(endpoint_error)

    if ways is None:
        if cached_ways:
            return cached_ways, "overpass_cached_fallback"
        raise MapMatchingError(
            f"Unable to query OpenStreetMap Overpass API ({' | '.join(mirror_errors)})."
        )

    if not ways:
        if cached_ways:
            return cached_ways, "overpass_cached_fallback"
        raise MapMatchingError(
            "OpenStreetMap returned 0 drivable road segments in the trajectory bounding box. "
            "Try increasing BBox Padding or verifying the trip's GNSS coordinates."
        )

    cache_payload = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "bbox": bbox,
        "way_count": len(ways),
        "ways": ways,
    }
    cache_path.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")
    return ways, "overpass_live"


def _build_enu_segments(
    ways: list[dict[str, Any]],
    origin_lat: float,
    origin_lon: float,
) -> list[dict[str, Any]]:
    """Project OSM way geometries into local ENU meters and split into segments."""
    segments: list[dict[str, Any]] = []
    for way in ways:
        coords = way["coords"]
        lats = np.array([pt[0] for pt in coords], dtype=float)
        lons = np.array([pt[1] for pt in coords], dtype=float)
        east_m, north_m = latlon_to_enu(lats, lons, origin_lat, origin_lon)

        for idx in range(len(coords) - 1):
            ax = float(east_m[idx])
            ay = float(north_m[idx])
            bx = float(east_m[idx + 1])
            by = float(north_m[idx + 1])
            seg_len = math.hypot(bx - ax, by - ay)
            if seg_len < 0.25:
                continue
            segments.append(
                {
                    "seg_idx": len(segments),
                    "way_id": way["id"],
                    "name": way["name"],
                    "highway": way["highway"],
                    "oneway": bool(way.get("oneway", False)),
                    "ax": ax,
                    "ay": ay,
                    "bx": bx,
                    "by": by,
                    "length_m": seg_len,
                    "heading_rad": math.atan2(by - ay, bx - ax),
                }
            )
    return segments


def _viterbi_map_match(
    src_east: np.ndarray,
    src_north: np.ndarray,
    src_heading: np.ndarray,
    src_speed: np.ndarray,
    segments: list[dict[str, Any]],
    max_snap_distance_m: float,
    sigma_z_m: float,
    heading_weight: float,
    top_k: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int | None], list[str], list[str]]:
    """
    Run heading-aware Viterbi HMM map matching across all trajectory samples.

    Returns
    -------
    mm_east, mm_north, mm_snapped (int 0/1), snap_distance_m (NaN if unmatched),
    way_ids, road_names, highway_types
    """
    n = len(src_east)
    if not segments:
        raise MapMatchingError("No valid non-zero road segments available for map matching.")

    ax = np.array([s["ax"] for s in segments], dtype=float)
    ay = np.array([s["ay"] for s in segments], dtype=float)
    bx = np.array([s["bx"] for s in segments], dtype=float)
    by = np.array([s["by"] for s in segments], dtype=float)
    dx = bx - ax
    dy = by - ay
    len_sq = np.maximum(dx * dx + dy * dy, 1e-12)

    candidates_per_step: list[list[dict[str, Any]]] = []
    for k in range(n):
        px = float(src_east[k])
        py = float(src_north[k])
        t_proj = np.clip(((px - ax) * dx + (py - ay) * dy) / len_sq, 0.0, 1.0)
        proj_x = ax + t_proj * dx
        proj_y = ay + t_proj * dy
        dists = np.hypot(px - proj_x, py - proj_y)

        within = np.where(dists <= max_snap_distance_m)[0]
        if within.size == 0:
            candidates_per_step.append([])
            continue

        order = within[np.argsort(dists[within])[:top_k]]
        step_cands: list[dict[str, Any]] = []
        moving = bool(np.isfinite(src_speed[k]) and src_speed[k] >= 1.5 and np.isfinite(src_heading[k]))
        for s_idx in order:
            seg = segments[int(s_idx)]
            d_m = float(dists[s_idx])
            spatial_cost = 0.5 * ((d_m / sigma_z_m) ** 2)

            head_cost = 0.0
            if moving:
                diff = _angle_diff_rad(float(src_heading[k]), seg["heading_rad"])
                if not seg["oneway"]:
                    diff = min(diff, abs(math.pi - diff))
                head_cost = heading_weight * (1.0 - math.cos(diff))

            step_cands.append(
                {
                    "seg_idx": int(s_idx),
                    "way_id": seg["way_id"],
                    "name": seg["name"],
                    "highway": seg["highway"],
                    "proj_e": float(proj_x[s_idx]),
                    "proj_n": float(proj_y[s_idx]),
                    "dist_m": d_m,
                    "emission_cost": spatial_cost + head_cost,
                }
            )
        candidates_per_step.append(step_cands)

    # Viterbi forward pass with break recovery across unmatched gaps
    dp_costs: list[np.ndarray] = []
    backptrs: list[np.ndarray] = []

    for k in range(n):
        cands = candidates_per_step[k]
        if not cands:
            dp_costs.append(np.array([], dtype=float))
            backptrs.append(np.array([], dtype=int))
            continue

        if k == 0 or not candidates_per_step[k - 1]:
            dp_costs.append(np.array([c["emission_cost"] for c in cands], dtype=float))
            backptrs.append(np.full(len(cands), -1, dtype=int))
            continue

        prev_cands = candidates_per_step[k - 1]
        prev_dp = dp_costs[k - 1]
        ds_traj = math.hypot(
            float(src_east[k] - src_east[k - 1]),
            float(src_north[k] - src_north[k - 1]),
        )

        cur_dp = np.empty(len(cands), dtype=float)
        cur_bp = np.empty(len(cands), dtype=int)

        for j, cand in enumerate(cands):
            best_cost = float("inf")
            best_i = 0
            for i, prev in enumerate(prev_cands):
                ds_snap = math.hypot(cand["proj_e"] - prev["proj_e"], cand["proj_n"] - prev["proj_n"])
                # Penalize topological jumps vs trajectory step length; reward staying on same OSM way
                trans_cost = abs(ds_snap - ds_traj) / max(sigma_z_m, 1.0)
                if cand["way_id"] != prev["way_id"]:
                    trans_cost += 0.35
                total = float(prev_dp[i]) + trans_cost + cand["emission_cost"]
                if total < best_cost:
                    best_cost = total
                    best_i = i
            cur_dp[j] = best_cost
            cur_bp[j] = best_i

        dp_costs.append(cur_dp)
        backptrs.append(cur_bp)

    # Backtrack segment-by-segment across contiguous matched runs
    chosen_idx: list[int | None] = [None] * n
    k = n - 1
    while k >= 0:
        if not candidates_per_step[k]:
            k -= 1
            continue
        best_j = int(np.argmin(dp_costs[k]))
        while k >= 0 and candidates_per_step[k]:
            chosen_idx[k] = best_j
            bp = int(backptrs[k][best_j])
            k -= 1
            if bp < 0:
                break
            best_j = bp

    mm_east = src_east.copy()
    mm_north = src_north.copy()
    mm_snapped = np.zeros(n, dtype=int)
    snap_dist = np.full(n, np.nan, dtype=float)
    way_ids: list[int | None] = [None] * n
    road_names: list[str] = ["Unmatched (Off-Road)"] * n
    highway_types: list[str] = ["unmatched"] * n

    for k in range(n):
        c_idx = chosen_idx[k]
        if c_idx is None:
            continue
        cand = candidates_per_step[k][c_idx]
        mm_east[k] = cand["proj_e"]
        mm_north[k] = cand["proj_n"]
        mm_snapped[k] = 1
        snap_dist[k] = cand["dist_m"]
        way_ids[k] = cand["way_id"]
        road_names[k] = cand["name"]
        highway_types[k] = cand["highway"]

    return mm_east, mm_north, mm_snapped, snap_dist, way_ids, road_names, highway_types


def _segment_stats(err_arr: np.ndarray, mask: np.ndarray) -> dict[str, float | None]:
    """Compute RMSE, MAE, and Max horizontal error on finite entries within mask."""
    vals = err_arr[mask & np.isfinite(err_arr)]
    if len(vals) == 0:
        return {"rmse_m": None, "mae_m": None, "max_m": None}
    return {
        "rmse_m": round(float(np.sqrt(np.mean(vals**2))), 3),
        "mae_m": round(float(np.mean(vals)), 3),
        "max_m": round(float(np.max(vals)), 3),
    }


def run_map_matching(
    processed_dir: Path,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Match EKF-fused or Pure Dead Reckoning trajectory onto OpenStreetMap roads.

    Parameters
    ----------
    options : dict, optional
        - source_trajectory: "ekf" (default if ready) or "dead_reckoning"
        - max_snap_distance_m: float (default 50.0)
        - sigma_z_m: float (default 12.0)
        - heading_weight: float (default 1.5, >= 0)
        - bbox_padding_m: float (default 150.0, >= 20)
        - refresh_osm: bool (default False)
    """
    processed_dir = Path(processed_dir)
    ekf_csv = processed_dir / "ekf_fusion.csv"
    ekf_meta_path = processed_dir / "ekf_fusion_meta.json"
    dr_csv = processed_dir / "dead_reckoning.csv"
    dr_meta_path = processed_dir / "dead_reckoning_meta.json"

    ekf_ready = ekf_csv.is_file() and ekf_meta_path.is_file()
    dr_ready = dr_csv.is_file() and dr_meta_path.is_file()

    if not dr_ready:
        raise MapMatchingError(
            "Dead Reckoning results not found. Run Phase 5 (and optionally Phase 6 EKF Fusion) first."
        )

    dr_meta = json.loads(dr_meta_path.read_text(encoding="utf-8"))
    if not dr_meta.get("has_reference_coordinates") or not dr_meta.get("origin_lat_lon"):
        raise MapMatchingError(
            "OpenStreetMap Map Matching requires mapped GNSS Latitude/Longitude coordinates in the dataset."
        )

    opts = options or {}
    requested_source = str(opts.get("source_trajectory") or ("ekf" if ekf_ready else "dead_reckoning")).strip().lower()
    if requested_source not in ("ekf", "dead_reckoning"):
        raise MapMatchingError("source_trajectory must be 'ekf' or 'dead_reckoning'.")
    if requested_source == "ekf" and not ekf_ready:
        raise MapMatchingError(
            "EKF fusion results not found. Run Phase 6 EKF Sensor Fusion first or select 'dead_reckoning'."
        )

    max_snap_m = float(opts.get("max_snap_distance_m", 50.0))
    sigma_z_m = float(opts.get("sigma_z_m", 12.0))
    heading_weight = float(opts.get("heading_weight", 1.5))
    bbox_padding_m = float(opts.get("bbox_padding_m", 150.0))
    refresh_osm = bool(opts.get("refresh_osm", False))

    for label, val in (
        ("max_snap_distance_m", max_snap_m),
        ("sigma_z_m", sigma_z_m),
        ("bbox_padding_m", bbox_padding_m),
    ):
        if not math.isfinite(val) or val <= 0:
            raise MapMatchingError(f"Map matching parameter '{label}' must be a finite positive number.")
    if not math.isfinite(heading_weight) or heading_weight < 0:
        raise MapMatchingError("Map matching parameter 'heading_weight' must be finite and >= 0.")
    if bbox_padding_m < 20.0 or bbox_padding_m > 2000.0:
        raise MapMatchingError("bbox_padding_m must be between 20 m and 2000 m.")

    origin_lat, origin_lon = dr_meta["origin_lat_lon"]
    origin_lat = float(origin_lat)
    origin_lon = float(origin_lon)
    if (
        not math.isfinite(origin_lat)
        or not math.isfinite(origin_lon)
        or abs(origin_lat) < 1e-9
        or abs(origin_lon) < 1e-9
    ):
        raise MapMatchingError("Origin latitude/longitude coordinates are zero or non-finite.")
    dr_df = pd.read_csv(dr_csv)

    if requested_source == "ekf":
        src_df = pd.read_csv(ekf_csv)
        if len(src_df) != len(dr_df):
            raise MapMatchingError(
                "Row count mismatch between ekf_fusion.csv and dead_reckoning.csv. Re-run Phase 6 EKF Fusion."
            )
        src_east = src_df["ekf_east_m"].to_numpy(dtype=float)
        src_north = src_df["ekf_north_m"].to_numpy(dtype=float)
        src_lat = src_df["ekf_lat"].to_numpy(dtype=float)
        src_lon = src_df["ekf_lon"].to_numpy(dtype=float)
        src_heading = src_df["ekf_heading_rad"].to_numpy(dtype=float)
        src_speed = src_df["ekf_speed_ms"].to_numpy(dtype=float)
        src_error = src_df["ekf_error_m"].to_numpy(dtype=float)
    else:
        src_east = dr_df["dr_east_m"].to_numpy(dtype=float)
        src_north = dr_df["dr_north_m"].to_numpy(dtype=float)
        src_lat = dr_df["dr_lat"].to_numpy(dtype=float)
        src_lon = dr_df["dr_lon"].to_numpy(dtype=float)
        src_heading = dr_df["dr_heading_rad"].to_numpy(dtype=float)
        src_speed = dr_df["dr_speed_ms"].to_numpy(dtype=float)
        src_error = dr_df["pos_error_m"].to_numpy(dtype=float)

    t_sec = dr_df["t_sec"].to_numpy(dtype=float)
    gnss_available = dr_df["gnss_available"].to_numpy(dtype=int) == 1
    outage_mask = ~gnss_available

    dr_east = dr_df["dr_east_m"].to_numpy(dtype=float)
    dr_north = dr_df["dr_north_m"].to_numpy(dtype=float)
    dr_lat = dr_df["dr_lat"].to_numpy(dtype=float)
    dr_lon = dr_df["dr_lon"].to_numpy(dtype=float)
    dr_error = dr_df["pos_error_m"].to_numpy(dtype=float)

    ref_lat = pd.to_numeric(dr_df["ref_lat"], errors="coerce").to_numpy(dtype=float)
    ref_lon = pd.to_numeric(dr_df["ref_lon"], errors="coerce").to_numpy(dtype=float)
    ref_east = pd.to_numeric(dr_df["ref_east_m"], errors="coerce").to_numpy(dtype=float)
    ref_north = pd.to_numeric(dr_df["ref_north_m"], errors="coerce").to_numpy(dtype=float)

    # Bounding box includes source + reference (if valid) so OSM map shows full road context
    all_lats = np.concatenate([src_lat[np.isfinite(src_lat)], ref_lat[np.isfinite(ref_lat)]])
    all_lons = np.concatenate([src_lon[np.isfinite(src_lon)], ref_lon[np.isfinite(ref_lon)]])
    bbox = _compute_bbox(all_lats, all_lons, padding_m=bbox_padding_m)

    ways, osm_source = fetch_osm_roads_for_bbox(bbox=bbox, processed_dir=processed_dir, refresh_osm=refresh_osm)
    segments = _build_enu_segments(ways=ways, origin_lat=origin_lat, origin_lon=origin_lon)

    mm_east, mm_north, mm_snapped, snap_dist, way_ids, road_names, highway_types = _viterbi_map_match(
        src_east=src_east,
        src_north=src_north,
        src_heading=src_heading,
        src_speed=src_speed,
        segments=segments,
        max_snap_distance_m=max_snap_m,
        sigma_z_m=sigma_z_m,
        heading_weight=heading_weight,
    )
    mm_lat, mm_lon = enu_to_latlon(mm_east, mm_north, origin_lat, origin_lon)

    valid_ref = np.isfinite(ref_east) & np.isfinite(ref_north)
    mm_error = np.where(valid_ref, np.hypot(mm_east - ref_east, mm_north - ref_north), np.nan)

    out_df = pd.DataFrame(
        {
            "t_sec": t_sec,
            "gnss_available": gnss_available.astype(int),
            "mm_east_m": np.round(mm_east, 4),
            "mm_north_m": np.round(mm_north, 4),
            "mm_lat": mm_lat,
            "mm_lon": mm_lon,
            "mm_snapped": mm_snapped,
            "snap_distance_m": np.round(snap_dist, 4),
            "osm_way_id": way_ids,
            "road_name": road_names,
            "highway_type": highway_types,
            "mm_error_m": np.round(mm_error, 4),
            "source_east_m": np.round(src_east, 4),
            "source_north_m": np.round(src_north, 4),
            "source_lat": src_lat,
            "source_lon": src_lon,
            "source_error_m": np.round(src_error, 4),
            "dr_east_m": np.round(dr_east, 4),
            "dr_north_m": np.round(dr_north, 4),
            "dr_lat": dr_lat,
            "dr_lon": dr_lon,
            "dr_error_m": np.round(dr_error, 4),
            "ref_east_m": np.round(ref_east, 4),
            "ref_north_m": np.round(ref_north, 4),
            "ref_lat": ref_lat,
            "ref_lon": ref_lon,
        }
    )
    out_df.to_csv(processed_dir / "map_matched.csv", index=False)

    n = len(t_sec)
    outage_indices = np.where(outage_mask)[0]
    if outage_indices.size > 0:
        end_out_idx = int(outage_indices[-1])
        post_mask = np.arange(n) > end_out_idx
    else:
        post_mask = np.zeros(n, dtype=bool)

    snapped_vals = snap_dist[np.isfinite(snap_dist)]
    snap_rate_pct = round(100.0 * float(np.sum(mm_snapped)) / max(1, n), 2)
    unique_roads = sorted(
        {
            name
            for name, snapped in zip(road_names, mm_snapped)
            if snapped == 1 and name != "Unnamed Road"
        }
    )

    meta = {
        "matched_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_trajectory": requested_source,
        "osm_source": osm_source,
        "sample_count": int(n),
        "snapped_count": int(np.sum(mm_snapped)),
        "snap_rate_pct": snap_rate_pct,
        "mean_snap_distance_m": round(float(np.mean(snapped_vals)), 3) if len(snapped_vals) else None,
        "max_snap_distance_m_observed": round(float(np.max(snapped_vals)), 3) if len(snapped_vals) else None,
        "outage_start_sec": dr_meta["outage_start_sec"],
        "outage_end_sec": dr_meta["outage_end_sec"],
        "bbox": bbox,
        "osm_way_count": len(ways),
        "osm_segment_count": len(segments),
        "unique_roads_matched": unique_roads[:25],
        "parameters": {
            "source_trajectory": requested_source,
            "max_snap_distance_m": max_snap_m,
            "sigma_z_m": sigma_z_m,
            "heading_weight": heading_weight,
            "bbox_padding_m": bbox_padding_m,
        },
        "metrics": {
            "full_trip": {
                "map_matched": _segment_stats(mm_error, np.ones(n, dtype=bool)),
                "source": _segment_stats(src_error, np.ones(n, dtype=bool)),
                "dead_reckoning": _segment_stats(dr_error, np.ones(n, dtype=bool)),
            },
            "outage_window": {
                "map_matched": _segment_stats(mm_error, outage_mask),
                "source": _segment_stats(src_error, outage_mask),
                "dead_reckoning": _segment_stats(dr_error, outage_mask),
            },
            "post_recovery": {
                "map_matched": _segment_stats(mm_error, post_mask),
                "source": _segment_stats(src_error, post_mask),
                "dead_reckoning": _segment_stats(dr_error, post_mask),
            },
        },
    }
    (processed_dir / "map_matching_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


def load_map_matching_status_and_series(
    processed_dir: Path,
    max_points: int = 800,
) -> dict[str, Any]:
    """Load Phase 7 prerequisites, OSM road geometries, and decimated WGS84 trajectories."""
    processed_dir = Path(processed_dir)
    ekf_ready = (processed_dir / "ekf_fusion.csv").is_file() and (
        processed_dir / "ekf_fusion_meta.json"
    ).is_file()
    dr_ready = (processed_dir / "dead_reckoning.csv").is_file() and (
        processed_dir / "dead_reckoning_meta.json"
    ).is_file()

    dr_meta = None
    if dr_ready:
        try:
            dr_meta = json.loads((processed_dir / "dead_reckoning_meta.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            dr_meta = None
    has_gnss = bool(dr_meta and dr_meta.get("has_reference_coordinates") and dr_meta.get("origin_lat_lon"))
    osm_cached = (processed_dir / "osm_roads.json").is_file()

    meta_path = processed_dir / "map_matching_meta.json"
    csv_path = processed_dir / "map_matched.csv"
    if not meta_path.is_file() or not csv_path.is_file():
        return {
            "ready": False,
            "ekf_ready": ekf_ready,
            "dr_ready": dr_ready,
            "has_gnss_coordinates": has_gnss,
            "osm_cached": osm_cached,
            "meta": None,
            "series": None,
            "osm_ways": None,
        }

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chart_columns = {
        "t_sec",
        "gnss_available",
        "mm_lat",
        "mm_lon",
        "mm_snapped",
        "road_name",
        "highway_type",
        "source_lat",
        "source_lon",
        "dr_lat",
        "dr_lon",
        "ref_lat",
        "ref_lon",
        "mm_error_m",
        "source_error_m",
        "dr_error_m",
    }
    df = pd.read_csv(csv_path, usecols=lambda column: column in chart_columns)
    step = max(1, len(df) // max_points)
    v = df.iloc[::step].reset_index(drop=True)

    def _clean(col: str, decimals: int = 6) -> list[float | None]:
        return [None if pd.isna(x) else round(float(x), decimals) for x in v[col]]

    series = {
        "t_sec": _clean("t_sec", 2),
        "gnss_available": v["gnss_available"].astype(int).tolist(),
        "mm_lat": _clean("mm_lat", 7),
        "mm_lon": _clean("mm_lon", 7),
        "mm_snapped": v["mm_snapped"].astype(int).tolist(),
        "road_name": v["road_name"].fillna("Unknown").astype(str).tolist(),
        "highway_type": v["highway_type"].fillna("unmatched").astype(str).tolist(),
        "source_lat": _clean("source_lat", 7),
        "source_lon": _clean("source_lon", 7),
        "dr_lat": _clean("dr_lat", 7),
        "dr_lon": _clean("dr_lon", 7),
        "ref_lat": _clean("ref_lat", 7),
        "ref_lon": _clean("ref_lon", 7),
        "mm_error_m": _clean("mm_error_m", 3),
        "source_error_m": _clean("source_error_m", 3),
        "dr_error_m": _clean("dr_error_m", 3),
    }

    osm_ways: list[dict[str, Any]] = []
    osm_cache_path = processed_dir / "osm_roads.json"
    if osm_cache_path.is_file():
        try:
            osm_data = json.loads(osm_cache_path.read_text(encoding="utf-8"))
            osm_ways = osm_data.get("ways", [])[:400]
        except (OSError, json.JSONDecodeError):
            osm_ways = []

    return {
        "ready": True,
        "ekf_ready": ekf_ready,
        "dr_ready": dr_ready,
        "has_gnss_coordinates": has_gnss,
        "osm_cached": osm_cached,
        "meta": meta,
        "series": series,
        "osm_ways": osm_ways,
    }
