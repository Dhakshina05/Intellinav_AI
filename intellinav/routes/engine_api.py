"""IntelliNav edge engine (idr_engine) endpoints used by the Edge Engine, Benchmark and Downloads pages."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from flask import Blueprint, abort, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "idrnet"
APK = ROOT / "mobile" / "build" / "app" / "outputs" / "flutter-apk"
DOWNLOADS = {
    "intellinav.apk": (APK, "app-release.apk"),
    "idrnet.onnx": (MODELS, "idrnet.onnx"),
    "idrnet.json": (MODELS, "idrnet.json"),
    "speedtracker.json": (MODELS, "speedtracker.json"),
    "metrics.json": (RESULTS, "metrics.json"),
    "summary.csv": (RESULTS, "summary.csv"),
    "outages.csv": (RESULTS, "outages.csv"),
    "MODEL_CARDS.md": (RESULTS, "MODEL_CARDS.md"),
}

engine_api_bp = Blueprint("engine_api", __name__)


def _splits() -> dict:
    return json.loads((ROOT / "idr_engine" / "eval" / "splits.json").read_text())


@engine_api_bp.route("/api/engine/trips", methods=["GET"])
def engine_trips():
    from idr_engine.io.iovnbd import DEFAULT_ROOT
    sp = _splits()
    have_data = Path(DEFAULT_ROOT).is_dir()
    osm = {p.name.split(".")[0] for p in (ROOT / "data" / "osm").glob("*.json.gz")}
    trips = [{"name": t, "split": s, "offline_map": t in osm}
             for s in ("test", "val", "train") for t in sp.get(s, [])]
    return jsonify({"dataset_available": have_data, "trips": trips})


@engine_api_bp.route("/api/engine/run", methods=["GET"])
def engine_run():
    """Run the streaming engine over one trip segment with a simulated GNSS blackout."""
    from idr_engine.engine import EngineConfig, IDREngine
    from idr_engine.eval.benchmark import _graph_for
    from idr_engine.geo import latlon_to_enu
    from idr_engine.io.iovnbd import load_trip
    from idr_engine.mapmatch.online import OnlineMapMatcher

    trip = request.args.get("trip", "Vta17")
    if trip not in [t for v in _splits().values() if isinstance(v, list) for t in v]:
        abort(400, "unknown trip")
    try:
        start = float(request.args.get("start", 240))
        dur = min(600.0, max(5.0, float(request.args.get("duration", 60))))
    except ValueError:
        abort(400, "start/duration must be numbers")
    sensor = request.args.get("sensor", "phone")
    use_map = request.args.get("map", "1") == "1"
    try:
        tr = load_trip(trip)
    except (FileNotFoundError, OSError):
        return jsonify({"error": "IO-VNBD data not found. Run scripts/fetch_iovnbd.sh first."}), 404
    df = tr.df
    seg = df.segment.to_numpy()
    s0 = int(np.bincount(seg).argmax())
    df = df[seg == s0].reset_index(drop=True)
    t = df.t.to_numpy() - df.t.iloc[0]
    start = min(start, max(0.0, t[-1] - dur - 5))
    graph = _graph_for(trip) if use_map else None
    eng = IDREngine.from_model(MODELS, EngineConfig(use_nhc=sensor == "vehicle",
                                                    map_matcher=OnlineMapMatcher(graph) if graph else None))
    if sensor == "vehicle":
        eng.model = eng.tracker = None
    A = df[["acc_x", "acc_y", "acc_z"]].to_numpy()
    W = df[["gyro_x", "gyro_y", "gyro_z"]].to_numpy()
    V = np.nan_to_num(df[["veh_ax", "veh_ay", "veh_yaw_rate"]].to_numpy(float))
    G = df[["gnss_lat", "gnss_lon", "gnss_speed", "gnss_course_deg", "gnss_accuracy", "gnss_sats"]].to_numpy()
    fix = df.gnss_new_fix.to_numpy() == 1
    gs = df.gt_speed.to_numpy()
    out = {"truth": [], "engine": [], "gnss": [], "modes": []}
    p0 = g0 = None
    dist = 0.0
    end_k = len(t) - 1
    for k in range(len(t)):
        if sensor == "vehicle":
            eng.push_vehicle_imu(t[k], *V[k])
        else:
            eng.push_imu(t[k], A[k], W[k])
        blk = start <= t[k] < start + dur
        if fix[k] and not blk:
            eng.push_gnss(t[k], *G[k])
            out["gnss"].append([round(G[k, 0], 6), round(G[k, 1], 6)])
        if blk and k > 0:
            dist += gs[k] * (t[k] - t[k - 1])
        if eng.origin is not None and (k % 5 == 0 or blk):
            s = eng.state()
            out["truth"].append([round(df.gt_lat[k], 6), round(df.gt_lon[k], 6)])
            out["engine"].append([round(s["display_lat"], 6), round(s["display_lon"], 6), int(blk)])
            if blk and p0 is None:
                p0, g0 = s["east"], s["north"]
                ge0 = latlon_to_enu(df.gt_lat[k], df.gt_lon[k], *eng.origin)
            if blk:
                end_k, pe = k, (s["east"], s["north"])
        if t[k] > start + dur + 60:
            break
    res = {"trip": trip, "sensor": sensor, "map": bool(graph), "start": start, "duration": dur, **out}
    if p0 is not None:
        ge1 = latlon_to_enu(df.gt_lat[end_k], df.gt_lon[end_k], *eng.origin)
        drift = float(np.hypot((pe[0] - p0) - (ge1[0] - ge0[0]), (pe[1] - g0) - (ge1[1] - ge0[1])))
        res.update(outage_distance_m=round(dist, 1), drift_m=round(drift, 1),
                   drift_pct=round(100 * drift / max(dist, 1e-6), 2))
    return jsonify(res)


@engine_api_bp.route("/api/engine/insight", methods=["GET"])
def engine_insight():
    """Run the engine over the start of a trip and return calibration + AI outputs once a second."""
    import math
    from idr_engine.engine import EngineConfig, IDREngine
    from idr_engine.io.iovnbd import load_trip

    trip = request.args.get("trip", "Vta17")
    if trip not in [t for v in _splits().values() if isinstance(v, list) for t in v]:
        abort(400, "unknown trip")
    try:
        span = min(1200.0, max(60.0, float(request.args.get("seconds", 600))))
    except ValueError:
        abort(400, "seconds must be a number")
    try:
        tr = load_trip(trip)
    except (FileNotFoundError, OSError):
        return jsonify({"error": "IO-VNBD data not found. Run scripts/fetch_iovnbd.sh first."}), 404
    df = tr.df
    seg = df.segment.to_numpy()
    df = df[seg == int(np.bincount(seg).argmax())].reset_index(drop=True)
    t = df.t.to_numpy() - df.t.iloc[0]
    eng = IDREngine.from_model(MODELS, EngineConfig())
    A = df[["acc_x", "acc_y", "acc_z"]].to_numpy()
    W = df[["gyro_x", "gyro_y", "gyro_z"]].to_numpy()
    G = df[["gnss_lat", "gnss_lon", "gnss_speed", "gnss_course_deg", "gnss_accuracy", "gnss_sats"]].to_numpy()
    fix = df.gnss_new_fix.to_numpy() == 1
    gs = df.gt_speed.to_numpy()

    def num(x, nd=3):
        x = float(x)
        return None if not math.isfinite(x) else round(x, nd)

    keys = ("t", "gt_speed", "ai_speed", "ai_std", "ekf_speed", "p_stationary", "p_shock", "p_handling",
            "calib_turns", "calib_resid_deg", "calibrated", "pos_std")
    out = {k: [] for k in keys}
    next_t = 0.0
    for k in range(len(t)):
        if t[k] > span:
            break
        eng.push_imu(t[k], A[k], W[k])
        if fix[k]:
            eng.push_gnss(t[k], *G[k])
        if t[k] >= next_t and eng.origin is not None:
            next_t = t[k] + 1.0
            s = eng.state()
            ml = s["ml"]
            row = (round(t[k], 1), num(gs[k]), num(ml["speed"]), num(ml["std"]), num(s["speed"]),
                   num(ml["p_stationary"]), num(ml["p_shock"]), num(ml["p_handling"]),
                   int(eng.calib.count), num(math.degrees(eng.calib.resid_ema), 2), bool(s["calibrated"]),
                   num(s["pos_std"], 2))
            for key, v in zip(keys, row):
                out[key].append(v)
    first = next((out["t"][i] for i, c in enumerate(out["calibrated"]) if c), None)
    return jsonify({"trip": trip, "seconds": span, "calibrated_at_s": first,
                    "min_turns": eng.calib.min_intervals, **out})


@engine_api_bp.route("/results/<path:name>")
def results_file(name: str):
    return send_from_directory(RESULTS, name)


@engine_api_bp.route("/downloads/<name>")
def download(name: str):
    if name not in DOWNLOADS:
        abort(404)
    d, f = DOWNLOADS[name]
    if not (d / f).is_file():
        abort(404)
    return send_from_directory(d, f, as_attachment=True, download_name=name)


def available_downloads() -> list[dict]:
    out = []
    for name, (d, f) in DOWNLOADS.items():
        p = d / f
        out.append({"name": name, "available": p.is_file(), "size_kb": round(p.stat().st_size / 1024) if p.is_file() else None})
    return out
