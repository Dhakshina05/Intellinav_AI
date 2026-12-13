"""Sensor-agnostic CSV adapter driven by a YAML sensor config (any IMU, any rate)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

UNIT = {
    "s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9,
    "m/s2": 1.0, "g": 9.80665,
    "rad/s": 1.0, "deg/s": np.pi / 180.0,
    "m/s": 1.0, "km/h": 1 / 3.6, "kmh": 1 / 3.6, "mph": 0.44704, "knots": 0.514444,
}


def load_config(path: str | Path) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def _col(df: pd.DataFrame, spec, default_unit: str = "s") -> np.ndarray:
    if isinstance(spec, str):
        spec = {"column": spec, "unit": default_unit}
    return df[spec["column"]].to_numpy(float) * UNIT[spec.get("unit", default_unit)]


def _vec(df: pd.DataFrame, spec) -> np.ndarray:
    cols = spec["columns"]
    sign = np.asarray(spec.get("sign", [1, 1, 1]), float)
    return df[cols].to_numpy(float) * UNIT[spec["unit"]] * sign


def read_stream(cfg: dict, imu_path: str | Path, gnss_path: str | Path | None = None):
    """Yield ("imu", t, payload) and ("gnss", t, payload) events in time order."""
    df = pd.read_csv(imu_path) if not isinstance(imu_path, pd.DataFrame) else imu_path
    t = _col(df, cfg["time"])
    t = t - t[0]
    events = []
    if cfg.get("frame") == "vehicle":
        v = cfg["vehicle"]
        a_f, a_l, w = _col(df, v["a_fwd"], "m/s2"), _col(df, v["a_lat"], "m/s2"), _col(df, v["yaw_rate"], "rad/s")
        for k in range(len(t)):
            events.append((t[k], 0, "vimu", (a_f[k], a_l[k], w[k])))
    else:
        acc, gyr = _vec(df, cfg["acc"]), _vec(df, cfg["gyro"])
        for k in range(len(t)):
            events.append((t[k], 0, "imu", (acc[k], gyr[k])))

    g = cfg.get("gnss")
    if g:
        gdf, gt = df, t
        if g.get("file") or gnss_path:
            gdf = pd.read_csv(gnss_path or g["file"])
            gt = _col(gdf, g.get("time", cfg["time"])) - _col(df, cfg["time"])[0]
        lat, lon = gdf[g["lat"]].to_numpy(float), gdf[g["lon"]].to_numpy(float)
        if g.get("new_fix_column"):
            new = gdf[g["new_fix_column"]].to_numpy() == 1
        else:
            new = np.r_[True, (np.diff(lat) != 0) | (np.diff(lon) != 0)]
        spd = _col(gdf, g["speed"], "m/s") if g.get("speed") else np.full(len(gdf), np.nan)
        get = lambda key: gdf[g[key]].to_numpy(float) if g.get(key) else np.full(len(gdf), np.nan)
        crs, acc_m, sats = get("course_deg"), get("accuracy_m"), get("satellites")
        for k in np.where(new & np.isfinite(lat) & np.isfinite(lon))[0]:
            events.append((gt[k], 1, "gnss", (lat[k], lon[k], spd[k], crs[k], acc_m[k], sats[k])))
    events.sort(key=lambda e: (e[0], e[1]))
    for t_, _, kind, payload in events:
        yield kind, t_, payload
