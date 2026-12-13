"""`idr` command line: run | bench | throughput | train | export."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "idrnet"


def _engine(model_dir, use_map_graph=None, **flags):
    from idr_engine.engine import EngineConfig, IDREngine
    mm = None
    if use_map_graph:
        from idr_engine.mapmatch.graph import RoadGraph
        from idr_engine.mapmatch.online import OnlineMapMatcher
        mm = OnlineMapMatcher(RoadGraph.load(use_map_graph))
    return IDREngine.from_model(model_dir, EngineConfig(map_matcher=mm, **flags))


def cmd_run(a):
    """Stream a CSV log through the engine and write the fused track."""
    import pandas as pd
    from idr_engine.io.generic import load_config, read_stream
    cfg = load_config(a.sensor_config)
    eng = _engine(a.model, a.map)
    outages = [tuple(map(float, o.split(":"))) for o in (a.outage or [])]
    rows, next_out = [], 0.0
    t0 = time.perf_counter()
    n = 0
    for kind, t, p in read_stream(cfg, a.imu, a.gnss):
        if kind == "imu":
            eng.push_imu(t, p[0], p[1]); n += 1
        elif kind == "vimu":
            eng.push_vehicle_imu(t, *p); n += 1
        elif not any(s <= t < e for s, e in outages):
            eng.push_gnss(t, *p)
        if t >= next_out and eng.ekf.initialised:
            s = eng.state()
            rows.append({k: s.get(k) for k in ("east", "north", "lat", "lon", "display_lat", "display_lon",
                                                 "speed", "course_deg", "pos_std", "mode", "calibrated")} | {"t": t})
            next_out = t + 1.0 / a.out_rate
    dt = time.perf_counter() - t0
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"{n} IMU samples in {dt:.2f}s ({n/dt:,.0f} samples/s); {len(rows)} states -> {a.out}")


def cmd_bench(a):
    from idr_engine.eval.report import make_results
    make_results(a.model, a.split, a.out, n_per_setting=a.n, seed=a.seed, quick=a.quick)


def cmd_throughput(a):
    """Realtime factor of the full engine at several IMU rates on this machine."""
    from idr_engine.geo import enu_to_latlon
    out = {}
    for rate in a.rates:
        eng = _engine(a.model)
        rng = np.random.default_rng(0)
        dur, dt = a.seconds, 1.0 / rate
        n = int(dur * rate)
        acc = rng.normal(0, 0.3, (n, 3)) + [0, 0, 9.81]
        gyr = rng.normal(0, 0.02, (n, 3))
        t0 = time.perf_counter()
        for k in range(n):
            t = k * dt
            eng.push_imu(t, acc[k], gyr[k])
            if k % rate == 0 and t < dur / 2:          # 1 Hz GNSS for the first half, then an outage
                la, lo = enu_to_latlon(10.0 * t, 0.0, 52.4, -1.5)
                eng.push_gnss(t, float(la), float(lo), 10.0, 90.0, 4.0, 20)
        wall = time.perf_counter() - t0
        out[rate] = {"samples": n, "wall_s": round(wall, 3), "realtime_factor": round(dur / wall, 1),
                     "us_per_sample": round(1e6 * wall / n, 1)}
        print(f"{rate:>4} Hz: {out[rate]['us_per_sample']:7.1f} us/sample, realtime x{out[rate]['realtime_factor']}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))


def cmd_train(a):
    if a.what in ("idrnet", "all"):
        from idr_engine.ml import train
        train.main(["--out", a.out, "--epochs", str(a.epochs)])
    if a.what in ("tracker", "all"):
        from idr_engine.ml import train_tracker
        train_tracker.main(["--out", a.out, "--epochs", str(a.epochs)])


def cmd_export(a):
    from idr_engine.eval.benchmark import load_torch_model
    from idr_engine.ml.idrnet import export_onnx, export_weights_json
    m = load_torch_model(a.model)
    export_onnx(m, Path(a.model) / "idrnet.onnx")
    export_weights_json(m, Path(a.model) / "idrnet.json")
    print("exported idrnet.onnx and idrnet.json to", a.model)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="idr", description="IntelliNav AI edge dead-reckoning engine")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the engine on a CSV log")
    r.add_argument("--imu", required=True)
    r.add_argument("--sensor-config", required=True)
    r.add_argument("--gnss", help="separate GNSS CSV (optional)")
    r.add_argument("--map", help="offline road graph (.json.gz)")
    r.add_argument("--outage", action="append", help="simulate GNSS outage START:END (s), repeatable")
    r.add_argument("--out-rate", type=float, default=10.0)
    r.add_argument("--out", default="track.csv")
    r.set_defaults(fn=cmd_run)

    b = sub.add_parser("bench", help="outage benchmark on IO-VNBD; writes results/")
    b.add_argument("--split", default="test")
    b.add_argument("--n", type=int, default=15, help="outages per setting per trip")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--quick", action="store_true")
    b.add_argument("--out", default="results")
    b.set_defaults(fn=cmd_bench)

    th = sub.add_parser("throughput", help="realtime factor at given IMU rates")
    th.add_argument("--rates", type=int, nargs="+", default=[10, 100, 200])
    th.add_argument("--seconds", type=float, default=120.0)
    th.add_argument("--out")
    th.set_defaults(fn=cmd_throughput)

    t = sub.add_parser("train", help="train the AI models")
    t.add_argument("what", choices=["idrnet", "tracker", "all"])
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--out", default=str(DEFAULT_MODEL))
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("export", help="export IDRNet to ONNX + JSON")
    e.set_defaults(fn=cmd_export)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
