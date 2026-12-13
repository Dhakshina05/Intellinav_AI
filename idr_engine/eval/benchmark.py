"""Outage benchmark against the SIH performance targets.

Protocol (held-out test trips only):
  * The engine runs causally through each trip with phone GNSS.
  * At many random moments (vehicle moving, engine calibrated) a copy of the
    engine is taken and all GNSS is removed until either a time budget or a
    travelled-distance budget is reached (simulated tunnel).
  * Ground truth is the vehicle's VBOX GNSS (10 Hz, high precision).

Two error figures are reported per outage:
  drift_m      |estimated displacement - true displacement| over the outage.
               This is INS drift: the error the dead reckoning *adds* during
               the blackout, independent of how good the phone GNSS was
               before it. It is compared to the <10 % of distance target.
  end_error_m  absolute position error at the end of the outage
               (includes the phone-GNSS error at the moment the outage began).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from idr_engine.engine import EngineConfig, IDREngine
from idr_engine.geo import latlon_to_enu
from idr_engine.io.iovnbd import Trip, load_trip
from idr_engine.ml.features import feature_matrix
from idr_engine.ml.idrnet import IDRNet, WINDOW

SPLITS = Path(__file__).resolve().parent / "splits.json"


class PrecomputedModel:
    """Batch-computed network outputs, served to the engine sample by sample.

    The network is causal and does not depend on the filter state, so its
    outputs can be computed for a whole trip at once (fast) and replayed.
    """

    def __init__(self, outputs: np.ndarray):
        self.out = outputs
        self.engine: IDREngine | None = None

    def __call__(self, _window):
        return self.out[self.engine.n_feat - 1]

    def __deepcopy__(self, memo):
        return self


def precompute_ml(model: IDRNet, df: pd.DataFrame) -> np.ndarray:
    f = feature_matrix(df[["acc_x", "acc_y", "acc_z"]].to_numpy(), df[["gyro_x", "gyro_y", "gyro_z"]].to_numpy())
    n = len(f)
    out = np.full((n, 5), np.nan, dtype=np.float32)
    idx = np.arange(WINDOW - 1, n)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(idx), 2048):
            b = idx[i:i + 2048]
            X = np.stack([f[k - WINDOW + 1:k + 1] for k in b])
            out[b] = model(torch.from_numpy(X)).numpy()
    return out


def load_torch_model(model_dir: Path | str) -> IDRNet:
    m = IDRNet()
    m.load_state_dict(torch.load(Path(model_dir) / "idrnet.pt", map_location="cpu"))
    return m


@dataclass
class OutageResult:
    trip: str
    kind: str              # "time" or "distance"
    budget: float          # seconds or metres
    t_start: float
    duration_s: float
    distance_m: float
    drift_m: float
    drift_pct: float
    end_error_m: float
    start_error_m: float
    mean_speed_ms: float
    scale_err_pct: float = float('nan')    # (|est disp| / |true disp| - 1) * 100
    angle_err_deg: float = float('nan')    # angle between est and true displacement
    calibrated: bool = True                 # was the online yaw calibration ready at outage start


def _gt_enu(df, origin):
    e, n = latlon_to_enu(df["gt_lat"].to_numpy(), df["gt_lon"].to_numpy(), *origin)
    return np.c_[e, n]


def run_trip(trip: Trip, cfg_factory, ml_out: np.ndarray | None, outages: list[tuple[str, float, float]],
             record_track: bool = False, phone_gnss: bool = True, tracker=None, sensor: str = "phone") -> tuple[list[OutageResult], dict]:
    """Run one trip; ``outages`` = list of (kind, budget, t_start) sorted by t_start."""
    df = trip.df
    t = df["t"].to_numpy()
    acc = df[["acc_x", "acc_y", "acc_z"]].to_numpy()
    gyr = df[["gyro_x", "gyro_y", "gyro_z"]].to_numpy()
    fix = df["gnss_new_fix"].to_numpy() == 1
    g = df[["gnss_lat", "gnss_lon", "gnss_speed", "gnss_course_deg", "gnss_accuracy", "gnss_sats"]].to_numpy()
    gt_speed = df["gt_speed"].to_numpy()
    seg = df["segment"].to_numpy()

    def new_engine():
        eng = IDREngine(None, cfg_factory(), copy.deepcopy(tracker) if tracker is not None else None)
        if ml_out is not None:
            eng.model = PrecomputedModel(ml_out)
            eng.model.engine = eng
        return eng

    engine = new_engine()

    results: list[OutageResult] = []
    track = [] if record_track else None
    pending = sorted(outages, key=lambda o: o[2])
    pi = 0
    gt = None

    vax = df["veh_ax"].to_numpy()
    vay = df["veh_ay"].to_numpy()
    vyaw = df["veh_yaw_rate"].to_numpy()

    def step(eng, k, with_gnss):
        if sensor == "vehicle":
            # External IMU already in the vehicle frame (the car's own yaw-rate + accelerometer unit)
            eng.push_vehicle_imu(float(t[k]), float(np.nan_to_num(vax[k])), float(np.nan_to_num(vay[k])),
                                 float(np.nan_to_num(vyaw[k])))
        else:
            eng.push_imu(float(t[k]), acc[k], gyr[k])
        if with_gnss and fix[k]:
            eng.push_gnss(float(t[k]), *g[k])

    for k in range(len(t)):
        if k > 0 and seg[k] != seg[k - 1]:
            # clock discontinuity: restart the engine on the new segment
            engine = new_engine()
            engine.n_feat = k
        step(engine, k, phone_gnss)
        if gt is None and engine.origin is not None:
            gt = _gt_enu(df, engine.origin)
        if record_track and engine.ekf.initialised:
            s = engine.ekf.x
            track.append((t[k], s[0], s[1], engine.deficit.mode.value))

        while pi < len(pending) and pending[pi][2] <= t[k]:
            kind, budget, _ = pending[pi]
            pi += 1
            if not (engine.ekf.initialised and gt is not None):
                continue
            sim = copy.deepcopy(engine)
            if ml_out is not None:
                sim.model = PrecomputedModel(ml_out)
                sim.model.engine = sim
            p0 = sim.ekf.x[:2].copy()
            g0 = gt[k].copy()
            dist = 0.0
            j = k
            while j + 1 < len(t) and seg[j + 1] == seg[k]:
                j += 1
                dist += gt_speed[j] * (t[j] - t[j - 1])
                step(sim, j, False)
                if (kind == "time" and t[j] - t[k] >= budget) or (kind == "distance" and dist >= budget):
                    break
            else:
                continue
            est_disp = sim.ekf.x[:2] - p0
            true_disp = gt[j] - g0
            drift = float(np.linalg.norm(est_disp - true_disp))
            results.append(OutageResult(
                trip=trip.name, kind=kind, budget=budget, t_start=float(t[k]), duration_s=float(t[j] - t[k]),
                distance_m=float(dist), drift_m=drift, drift_pct=float(100 * drift / max(dist, 1e-6)),
                end_error_m=float(np.linalg.norm(sim.ekf.x[:2] - gt[j])),
                start_error_m=float(np.linalg.norm(p0 - g0)),
                mean_speed_ms=float(dist / max(1e-6, t[j] - t[k])),
                scale_err_pct=float(100 * (np.linalg.norm(est_disp) / max(1e-6, np.linalg.norm(true_disp)) - 1)),
                calibrated=bool(engine.calib.ready or sensor == "vehicle"),
                angle_err_deg=float(np.degrees(abs(math.atan2(
                    est_disp[0] * true_disp[1] - est_disp[1] * true_disp[0], est_disp @ true_disp)))),
            ))

    info = {"gnss_aided_rmse_m": float("nan")}
    if track:
        info["track"] = track
    return results, info


def plan_outages(trip: Trip, n_per_setting: int, rng: np.random.Generator, warmup_s: float = 240.0,
                 settings=(("time", 30.0), ("time", 60.0), ("time", 120.0), ("distance", 50.0), ("distance", 1000.0),
                           ("time", 10.0))):
    df = trip.df
    t = df["t"].to_numpy()
    v = df["gt_speed"].to_numpy()
    moving = np.flatnonzero((t > warmup_s) & (v > 3.0) & (t < t[-1] - 130))
    if len(moving) == 0:
        return []
    plans = []
    for kind, budget in settings:
        # Settings added after the first published run draw from their own generator,
        # so the original outages (and results/regression_baseline.json) stay reproducible.
        g = rng if (kind, budget) in _ORIGINAL_SETTINGS else np.random.default_rng(
            [int(budget), len(t), int(t[moving[0]] * 1000) % (2 ** 31)])
        picks = g.choice(moving, size=min(n_per_setting, len(moving)), replace=False)
        plans += [(kind, budget, float(t[p])) for p in picks]
    return plans


_ORIGINAL_SETTINGS = {("time", 30.0), ("time", 60.0), ("time", 120.0), ("distance", 50.0), ("distance", 1000.0)}


def summarise(results: list[OutageResult]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame()
    df = pd.DataFrame([asdict(r) for r in results])
    def row(setting, kind, budget, g):
        return {
            "setting": setting, "kind": kind, "budget": budget, "n": len(g),
            "mean_distance_m": g.distance_m.mean(),
            "drift_m_median": g.drift_m.median(), "drift_m_p90": g.drift_m.quantile(0.9),
            "drift_pct_median": g.drift_pct.median(), "drift_pct_mean": g.drift_pct.mean(),
            "drift_pct_p90": g.drift_pct.quantile(0.9),
            "pass_rate_10pct": float((g.drift_pct < 10.0).mean()),
            "end_error_m_median": g.end_error_m.median(),
            "scale_err_pct_median": g.scale_err_pct.median(),
            "abs_scale_err_pct_median": g.scale_err_pct.abs().median(),
            "angle_err_deg_median": g.angle_err_deg.median(),
        }

    rows = [row(f"{int(b)} {'s' if k == 'time' else 'm'}", k, b, g) for (k, b), g in df.groupby(["kind", "budget"])]
    # Problem statement case: 1 km driven at about 60 km/h (mean speed 50-70 km/h)
    g60 = df[(df.kind == "distance") & (df.budget == 1000.0) & df.mean_speed_ms.between(50 / 3.6, 70 / 3.6)]
    if len(g60):
        rows.append(row("1 km @ 50-70 km/h", "distance_60kmh", 1000.0, g60))
    return pd.DataFrame(rows).sort_values(["kind", "budget"])


ABLATIONS = {
    "gyro_only_const_speed": dict(use_ml_speed=False, use_zupt=False, use_nhc=False, use_ml_variance=False,
                                  use_tracker=False),
    "window_net_speed": dict(use_ml_speed=True, use_zupt=False, use_nhc=False, use_ml_variance=True, use_tracker=False),
    "ai_tracker": dict(use_ml_speed=True, use_zupt=False, use_nhc=False, use_ml_variance=True, use_tracker=True),
    "ai_tracker_zupt": dict(use_ml_speed=True, use_zupt=True, use_nhc=False, use_ml_variance=True, use_tracker=True),
    "ai_tracker_map": dict(use_ml_speed=True, use_zupt=False, use_nhc=False, use_ml_variance=True, use_tracker=True,
                           use_map=True),
    "full_no_map": dict(use_ml_speed=True, use_zupt=True, use_nhc=False, use_ml_variance=True),
    "full_with_map": dict(use_ml_speed=True, use_zupt=True, use_nhc=False, use_ml_variance=True, use_map=True),
    "gyro_const_speed_map": dict(use_ml_speed=False, use_zupt=False, use_nhc=False, use_ml_variance=False,
                                 use_tracker=False, use_map=True),
}

OSM_DIR = Path(__file__).resolve().parents[2] / "data" / "osm"


def _graph_for(trip_name: str):
    from idr_engine.mapmatch.graph import RoadGraph
    p = OSM_DIR / f"{trip_name}.json.gz"
    return RoadGraph.load(p) if p.is_file() else None


def run_benchmark(model_dir: str, trips: list[str], n_per_setting: int = 20, seed: int = 0,
                  configs: dict | None = None, extra_cfg: dict | None = None, verbose: bool = True,
                  sensor: str = "phone"):
    model = load_torch_model(model_dir)
    from idr_engine.ml.speedtracker import NumpySpeedTracker
    tpath = Path(model_dir) / "speedtracker.json"
    tracker = NumpySpeedTracker.load(tpath) if tpath.is_file() else None
    configs = configs or {"full_no_map": ABLATIONS["full_no_map"]}
    rng = np.random.default_rng(seed)
    loaded = {}
    for name in trips:
        tr = load_trip(name)
        loaded[name] = (tr, precompute_ml(model, tr.df), plan_outages(tr, n_per_setting, rng))
    out = {}
    for cname, flags in configs.items():
        t0 = time.time()
        res = []
        for name, (tr, ml, plans) in loaded.items():
            flags_ = dict(flags)
            use_map = flags_.pop("use_map", False)
            graph = _graph_for(name) if use_map else None
            if use_map and graph is None:
                print(f"  ({name}: no offline map, running without it)")

            def factory(flags=flags_, graph=graph):
                from idr_engine.mapmatch.online import OnlineMapMatcher
                mm = OnlineMapMatcher(graph) if graph is not None else None
                return EngineConfig(**{**flags, **(extra_cfg or {})}, map_matcher=mm)
            r, _ = run_trip(tr, factory, ml if sensor == "phone" else None, plans,
                            tracker=tracker if sensor == "phone" else None, sensor=sensor)
            res += r
        out[cname] = res
        if verbose:
            s = summarise(res)
            print(f"\n== {cname} ({time.time()-t0:.0f}s, {len(res)} outages)")
            print(s[["setting", "n", "mean_distance_m", "drift_m_median", "drift_pct_median", "drift_pct_p90",
                     "pass_rate_10pct", "abs_scale_err_pct_median", "scale_err_pct_median", "angle_err_deg_median"]].round(2).to_string(index=False))
    return out
