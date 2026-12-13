"""Copy models + a demo trip + its offline road graph into the Flutter app, and
write golden vectors (Python engine outputs) for the Dart parity tests.

    python scripts/export_mobile_assets.py --trip Vta17
"""

import argparse
import gzip
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idr_engine.engine import EngineConfig, IDREngine  # noqa: E402
from idr_engine.io.iovnbd import load_trip  # noqa: E402
from idr_engine.mapmatch.graph import RoadGraph  # noqa: E402
from idr_engine.mapmatch.online import OnlineMapMatcher  # noqa: E402
from idr_engine.ml.features import FeatureStream  # noqa: E402
from idr_engine.ml.idrnet import WINDOW  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "mobile"
COLS = ["t", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", "gnss_new_fix", "gnss_lat", "gnss_lon",
        "gnss_speed", "gnss_course_deg", "gnss_accuracy", "gnss_sats", "gt_lat", "gt_lon", "gt_speed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trip", default="Vta17")
    ap.add_argument("--model", default=str(ROOT / "models" / "idrnet"))
    ap.add_argument("--golden-samples", type=int, default=2500)
    a = ap.parse_args()

    assets = APP / "assets"
    (assets / "models").mkdir(parents=True, exist_ok=True)
    (assets / "trips").mkdir(parents=True, exist_ok=True)
    (assets / "maps").mkdir(parents=True, exist_ok=True)
    for f in ("idrnet.json", "speedtracker.json"):
        shutil.copy(Path(a.model) / f, assets / "models" / f)
    graph_src = ROOT / "data" / "osm" / f"{a.trip}.json.gz"
    shutil.copy(graph_src, assets / "maps" / f"{a.trip}.json.gz")

    tr = load_trip(a.trip)
    df = tr.df[tr.df.segment == tr.df.segment.mode()[0]].reset_index(drop=True)
    df["t"] = df["t"] - df["t"].iloc[0]
    with gzip.open(assets / "trips" / f"{a.trip}.csv.gz", "wt") as f:
        df[COLS].to_csv(f, index=False, float_format="%.10g")
    import pandas as pd
    df = pd.read_csv(assets / "trips" / f"{a.trip}.csv.gz")      # golden run uses exactly the app's input

    # ---- golden vectors: run the python engine (real numpy nets, map) with a 60 s outage
    gdir = APP / "test" / "golden"
    gdir.mkdir(parents=True, exist_ok=True)
    n = min(a.golden_samples, len(df))
    sub = df.iloc[:n]
    graph = RoadGraph.load(graph_src)
    eng = IDREngine.from_model(a.model, EngineConfig(use_nhc=False, map_matcher=OnlineMapMatcher(graph)))
    out_lo, out_hi = 0.55 * sub.t.iloc[-1], 0.55 * sub.t.iloc[-1] + 60.0
    states = []
    for k, r in enumerate(sub.itertuples(index=False)):
        eng.push_imu(r.t, [r.acc_x, r.acc_y, r.acc_z], [r.gyro_x, r.gyro_y, r.gyro_z])
        if r.gnss_new_fix == 1 and not (out_lo <= r.t < out_hi):
            eng.push_gnss(r.t, r.gnss_lat, r.gnss_lon, r.gnss_speed, r.gnss_course_deg, r.gnss_accuracy, r.gnss_sats)
        if k % 10 == 9 and eng.ekf.initialised:
            s = eng.state()
            states.append([k, s["east"], s["north"], s["heading"], s["speed"], s["pos_std"], s["mode"]])
    # component-level vectors
    rng = np.random.default_rng(0)
    acc = rng.normal(0, 1, (WINDOW, 3)) + [0, 0, 9.8]
    gyr = rng.normal(0, 0.1, (WINDOW, 3))
    fs = FeatureStream()
    feats = np.stack([fs.push(x, g) for x, g in zip(acc, gyr)]).astype(float)
    net_out = eng.model(feats)
    tr_ = eng.tracker
    tr_.reset(12.0)
    trk = [tr_.step(feats[i * 10:(i + 1) * 10].mean(0).tolist() + feats[i * 10:(i + 1) * 10].std(0).tolist() + [1.0, 0.5])
           for i in range(5)]
    golden = {"trip": a.trip, "n": n, "outage": [out_lo, out_hi], "states": states,
              "features": {"acc": acc.tolist(), "gyro": gyr.tolist(), "out": feats.tolist()},
              "idrnet_out": list(map(float, net_out)), "tracker_out": trk}
    (gdir / "engine_golden.json").write_text(json.dumps(golden))
    print(f"assets + golden written ({len(states)} states, outage {out_lo:.0f}-{out_hi:.0f}s)")


if __name__ == "__main__":
    main()
