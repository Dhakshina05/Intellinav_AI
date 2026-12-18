"""Generate the committed `results/` folder: metrics, plots, interactive map, model cards.

    idr bench --split test --out results
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from idr_engine.eval.benchmark import ABLATIONS, run_benchmark, summarise

SPLITS = Path(__file__).with_name("splits.json")

PHONE_CONFIGS = ["gyro_only_const_speed", "window_net_speed", "ai_tracker", "ai_tracker_zupt",
                 "ai_tracker_map", "full_with_map"]
VEHICLE_CONFIGS = {"vehicle_imu": dict(use_nhc=True), "vehicle_imu_map": dict(use_nhc=True, use_map=True)}

LABEL = {
    "gyro_only_const_speed": "Baseline: gyro + last GNSS speed",
    "window_net_speed": "AI window speed net",
    "ai_tracker": "AI outage speed tracker",
    "ai_tracker_zupt": "AI tracker + ZUPT/ZARU",
    "ai_tracker_map": "AI tracker + offline map",
    "full_with_map": "Phone: full engine (AI + ZUPT + map)",
    "vehicle_imu": "Vehicle IMU, no map",
    "vehicle_imu_map": "Vehicle IMU: full engine + map",
}

# reference palette (light), fixed slot order
C_BLUE, C_ORANGE, C_AQUA = "#257de0", "#f47230", "#00b894"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_drift_bars(summ: dict[str, pd.DataFrame], configs: list[str], path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    settings = list(summ[configs[0]]["setting"])
    colors = [C_BLUE, C_ORANGE, C_AQUA]
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=150)
    w = 0.8 / len(configs)
    x = np.arange(len(settings))
    for i, c in enumerate(configs):
        s = summ[c].set_index("setting").reindex(settings)
        ax.bar(x + (i - (len(configs) - 1) / 2) * w, s["drift_pct_median"], w * 0.92, color=colors[i],
               label=LABEL[c], edgecolor="white", linewidth=1)
    ax.axhline(10, color=TXT, lw=1, ls=(0, (4, 3)))
    ax.text(-0.45, 10.6, "SIH target: 10 % of distance", ha="left", va="bottom", color=TXT, fontsize=9)
    ax.set_xticks(x, [f"outage {s}" for s in settings])
    ax.set_ylabel("Median drift, % of distance travelled", color=TXT2, fontsize=9)
    ax.set_title(title, color=TXT, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_drift_cdf(results: dict[str, list], configs: list[str], path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for c, col in zip(configs, [C_BLUE, C_ORANGE, C_AQUA]):
        d = np.sort([r.drift_pct for r in results[c]])
        ax.plot(d, np.arange(1, len(d) + 1) / len(d), color=col, lw=2, label=LABEL[c])
    ax.axvline(10, color=TXT, lw=1, ls=(0, (4, 3)))
    ax.set_xlim(0, 80)
    ax.set_xlabel("Drift, % of distance (all outage settings pooled)", color=TXT2, fontsize=9)
    ax.set_ylabel("Share of outages", color=TXT2, fontsize=9)
    ax.set_title("How often each setup stays under a drift level", color=TXT, fontsize=11, loc="left")
    _style(ax)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def trajectory_with_outage(trip_name: str, model_dir: str, t_start: float, dur: float, sensor="phone", use_map=True):
    """Run a whole trip with one long GNSS blackout; return truth, GNSS, fused track (lat/lon)."""
    from idr_engine.engine import EngineConfig, IDREngine
    from idr_engine.eval.benchmark import _graph_for
    from idr_engine.io.iovnbd import load_trip
    from idr_engine.mapmatch.online import OnlineMapMatcher
    from idr_engine.geo import enu_to_latlon
    tr = load_trip(trip_name)
    df = tr.df
    seg = df.segment.to_numpy()
    s0 = seg[np.searchsorted(df.t.to_numpy(), t_start)]
    df = df[seg == s0].reset_index(drop=True)
    g = _graph_for(trip_name) if use_map else None
    flags = dict(ABLATIONS["full_with_map"]) if sensor == "phone" else dict(use_nhc=True)
    flags.pop("use_map", None)
    eng = IDREngine.from_model(model_dir, EngineConfig(**flags, map_matcher=OnlineMapMatcher(g) if g else None))
    if sensor != "phone":
        eng.tracker = None
    t = df.t.to_numpy()
    fix = df.gnss_new_fix.to_numpy() == 1
    G = df[["gnss_lat", "gnss_lon", "gnss_speed", "gnss_course_deg", "gnss_accuracy", "gnss_sats"]].to_numpy()
    A = df[["acc_x", "acc_y", "acc_z"]].to_numpy()
    W = df[["gyro_x", "gyro_y", "gyro_z"]].to_numpy()
    rows = []
    for k in range(len(t)):
        if sensor == "phone":
            eng.push_imu(t[k], A[k], W[k])
        else:
            eng.push_vehicle_imu(t[k], *np.nan_to_num(df.loc[k, ["veh_ax", "veh_ay", "veh_yaw_rate"]].to_numpy(float)))
        in_out = t_start <= t[k] < t_start + dur
        if fix[k] and not in_out:
            eng.push_gnss(t[k], *G[k])
        if eng.origin is not None and (k % 5 == 0 or fix[k]):
            s = eng.state()
            rows.append(dict(t=t[k], lat=s["display_lat"], lon=s["display_lon"], mode=s["mode"], outage=in_out,
                             gt_lat=df.gt_lat[k], gt_lon=df.gt_lon[k],
                             gnss_lat=G[k, 0] if fix[k] else np.nan, gnss_lon=G[k, 1] if fix[k] else np.nan))
    return pd.DataFrame(rows)


def plot_trajectory(tr: pd.DataFrame, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lat0, lon0 = tr.gt_lat.iloc[0], tr.gt_lon.iloc[0]
    k = 111_320.0
    xy = lambda la, lo: ((lo - lon0) * k * np.cos(np.radians(lat0)), (la - lat0) * k)
    o = tr[tr.outage]
    pad = 300
    win = tr[(tr.t >= o.t.min() - 60) & (tr.t <= o.t.max() + 60)]
    fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=150)
    gx, gy = xy(win.gt_lat, win.gt_lon)
    ax.plot(gx, gy, color="#9c9c9c", lw=4, solid_capstyle="round", label="Ground truth (VBOX)")
    f = win.dropna(subset=["gnss_lat"])
    fx, fy = xy(f.gnss_lat, f.gnss_lon)
    ax.scatter(fx, fy, s=14, color=C_BLUE, label="Phone GNSS fixes", zorder=3, edgecolors="white", linewidths=0.6)
    ex, ey = xy(win.lat, win.lon)
    ax.plot(ex, ey, color=C_ORANGE, lw=2, label="IntelliNav engine output", zorder=4)
    ox, oy = xy(o.lat, o.lon)
    ax.plot(ox, oy, color=C_ORANGE, lw=3.5, zorder=4)
    ax.plot([], [], color=C_ORANGE, lw=3.5, label=f"…during {o.t.max()-o.t.min():.0f} s GNSS blackout")
    tx, ty = xy(o.gt_lat.iloc[-1], o.gt_lon.iloc[-1])
    end_err = float(np.hypot(ox.iloc[-1] - tx, oy.iloc[-1] - ty))
    ax.annotate(f"end of blackout: {end_err:.0f} m off", (ox.iloc[-1], oy.iloc[-1]), xytext=(12, -14),
                textcoords="offset points", fontsize=9, color=TXT)
    # square view box around the drive so long straight roads do not squash the plot
    xs = np.r_[gx, ex]; ys = np.r_[gy, ey]
    cx, cy = (np.nanmin(xs) + np.nanmax(xs)) / 2, (np.nanmin(ys) + np.nanmax(ys)) / 2
    half = 0.55 * max(np.nanmax(xs) - np.nanmin(xs), np.nanmax(ys) - np.nanmin(ys), 100)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    ax.set_xlabel("East (m)", color=TXT2, fontsize=9)
    ax.set_ylabel("North (m)", color=TXT2, fontsize=9)
    ax.set_title(title, color=TXT, fontsize=11, loc="left")
    _style(ax)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return end_err


def write_map_html(tracks: dict[str, pd.DataFrame], path: Path):
    """Self-contained Leaflet page (tiles from OpenStreetMap when online)."""
    data = {}
    for name, tr in tracks.items():
        o = tr[tr.outage]
        data[name] = {
            "truth": tr[["gt_lat", "gt_lon"]].round(6).values.tolist(),
            "engine": tr[["lat", "lon"]].round(6).values.tolist(),
            "outage": o[["lat", "lon"]].round(6).values.tolist(),
            "gnss": tr.dropna(subset=["gnss_lat"])[["gnss_lat", "gnss_lon"]].round(6).values.tolist(),
        }
    html = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>IntelliNav AI - GNSS blackout tracks</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>body{margin:0;font:14px system-ui,sans-serif;color:#191919}#bar{padding:8px 12px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
#map{height:calc(100vh - 48px)}.k{display:inline-flex;align-items:center;gap:6px;color:#666}.k i{width:18px;height:4px;border-radius:2px;display:inline-block}</style>
</head><body><div id="bar"><b>Trip</b><select id="sel"></select>
<span class="k"><i style="background:#9c9c9c"></i>Ground truth</span>
<span class="k"><i style="background:#257de0;height:8px;width:8px;border-radius:50%"></i>Phone GNSS</span>
<span class="k"><i style="background:#f47230"></i>Engine (thick = during blackout)</span></div><div id="map"></div>
<script>const D=__DATA__;const m=L.map('map');L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap'}).addTo(m);
let g=L.layerGroup().addTo(m);const sel=document.getElementById('sel');Object.keys(D).forEach(k=>sel.add(new Option(k,k)));
function show(k){g.clearLayers();const d=D[k];L.polyline(d.truth,{color:'#9c9c9c',weight:6,opacity:.8}).addTo(g);
d.gnss.forEach(p=>L.circleMarker(p,{radius:4,color:'#fff',weight:1,fillColor:'#257de0',fillOpacity:1}).addTo(g));
L.polyline(d.engine,{color:'#f47230',weight:2}).addTo(g);const o=L.polyline(d.outage,{color:'#f47230',weight:5}).addTo(g);
o.bindTooltip('GNSS blackout: engine running on IMU + AI + map only');m.fitBounds(o.getBounds().pad(1.5));}
sel.onchange=()=>show(sel.value);show(sel.value);</script></body></html>"""
    path.write_text(html.replace("__DATA__", json.dumps(data)))


def model_cards(model_dir: Path, out: Path):
    tm = json.loads((model_dir / "speedtracker_metrics.json").read_text())
    im = json.loads((model_dir / "metrics.json").read_text()) if (model_dir / "metrics.json").is_file() else {}
    sp = json.loads(SPLITS.read_text())
    lines = ["# Model cards", "",
             f"Data: IO-VNBD Synchronised V+S. Train trips: {', '.join(sp['train'])}. "
             f"Validation: {', '.join(sp['val'])}. Held-out test: {', '.join(sp['test'])}.", "",
             "## AI outage speed tracker (`speedtracker.json`)", "",
             "GRU cell (64 units, ~18k parameters) stepping once per second on 18 IMU block features. "
             "Anchored to the last GNSS speed, outputs speed and its uncertainty while GNSS is lost. "
             "Pure-numpy and pure-Dart runtimes; no GPU needed.", "",
             "| Outage | Distance error (median) AI tracker | Hold last GNSS speed | Speed RMSE m/s |",
             "|---|---|---|---|"]
    for k, v in tm["test"].items():
        lines.append(f"| {k} | {v['dist_err_pct_median']:.1f} % | {v['hold_dist_err_pct_median']:.1f} % | {v['rmse_ms']:.2f} |")
    lines += ["", "## IDRNet window model (`idrnet.json` / `idrnet.onnx`)", "",
              "Conv1d x2 + GRU(48), 10 s window at 10 Hz, multi-task: speed + log-variance, stationary, "
              "road shock (pothole/bump), phone handling. Used for ZUPT/ZARU and to gate updates. "
              "Trained with random 3-D rotation augmentation so it works in any phone orientation.", ""]
    if im:
        lines += ["```json", json.dumps(im, indent=2)[:1500], "```", ""]
    lines += ["## Limits", "",
              "- Absolute speed from a phone IMU alone is weakly observable: the window model's speed is not "
              "accurate on its own (see metrics). The tracker is accurate because it is anchored to the last GNSS speed.",
              "- Phone GNSS in IO-VNBD is logged about every 10 s, which limits calibration speed.", ""]
    (out / "MODEL_CARDS.md").write_text("\n".join(lines))


def make_tracks(model_dir: str, outages: pd.DataFrame, out_p: Path, names=None):
    """Position plots + interactive map for a median 120 s outage of the full phone engine."""
    tracks = {}
    for name in names or ["Vw14b", "S1", "Vta17"]:
        df = outages[(outages.config == "full_with_map") & (outages.trip == name) & (outages.kind == "time")
                     & (outages.budget == 120.0)]
        if df.empty:
            continue
        r = df.sort_values("drift_pct").iloc[len(df) // 2]          # a median outage, not the best one
        tr = trajectory_with_outage(name, model_dir, float(r.t_start), 120.0)
        tracks[f"{name} (phone, 120 s blackout)"] = tr
        plot_trajectory(tr, out_p / "plots" / f"track_{name}.png", f"Trip {name}: 120 s GNSS blackout (phone + AI + map)")
    if tracks:
        write_map_html(tracks, out_p / "tracks.html")


def make_results(model_dir: str, split: str = "test", out: str = "results", n_per_setting: int = 15,
                 seed: int = 0, quick: bool = False):
    out_p = Path(out)
    (out_p / "plots").mkdir(parents=True, exist_ok=True)
    trips = json.loads(SPLITS.read_text())[split]
    if quick:
        trips, n_per_setting = trips[:2], 4
    t0 = time.time()
    phone = run_benchmark(model_dir, trips, n_per_setting, seed,
                          configs={c: ABLATIONS[c] for c in PHONE_CONFIGS}, verbose=True)
    veh = run_benchmark(model_dir, trips, n_per_setting, seed, configs=VEHICLE_CONFIGS, verbose=True, sensor="vehicle")
    allres = {**phone, **veh}
    summ = {c: summarise(r) for c, r in allres.items()}

    rows = []
    for c, r in allres.items():
        rows += [asdict(x) | {"config": c} for x in r]
    pd.DataFrame(rows).to_csv(out_p / "outages.csv", index=False)
    table = pd.concat([s.assign(config=c, label=LABEL[c]) for c, s in summ.items()], ignore_index=True)
    table.round(3).to_csv(out_p / "summary.csv", index=False)
    per_trip = (pd.DataFrame(rows).groupby(["config", "trip"])
                .agg(n=("drift_pct", "size"), drift_pct_median=("drift_pct", "median"),
                     pass_rate_10pct=("drift_pct", lambda x: float((x < 10).mean())))
                .round(3).reset_index())
    per_trip.to_csv(out_p / "per_trip.csv", index=False)

    metrics = {
        "split": split, "trips": trips, "outages_per_setting_per_trip": n_per_setting, "seed": seed,
        "configs": {c: {r["setting"]: {k: (round(float(r[k]), 3)) for k in
                                       ("n", "mean_distance_m", "drift_m_median", "drift_pct_median",
                                        "drift_pct_p90", "pass_rate_10pct")}
                        for _, r in s.iterrows()} for c, s in summ.items()},
        "runtime_s": round(time.time() - t0, 1),
    }
    (out_p / "metrics.json").write_text(json.dumps(metrics, indent=2))

    plot_drift_bars(summ, ["gyro_only_const_speed", "ai_tracker", "full_with_map"], out_p / "plots" / "drift_phone.png",
                    "Phone IMU: drift during GNSS outages (held-out test trips)")
    plot_drift_bars(summ, ["gyro_only_const_speed", "vehicle_imu", "vehicle_imu_map"], out_p / "plots" / "drift_vehicle.png",
                    "Vehicle-grade IMU: drift during GNSS outages (held-out test trips)")
    plot_drift_cdf(allres, ["gyro_only_const_speed", "full_with_map", "vehicle_imu_map"], out_p / "plots" / "drift_cdf.png")

    make_tracks(model_dir, pd.DataFrame(rows), out_p, trips[:1] if quick else None)
    model_cards(Path(model_dir), out_p)
    print(f"results written to {out_p} in {time.time()-t0:.0f}s")
    return metrics
