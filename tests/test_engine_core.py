"""Unit tests for the edge engine (synthetic data with known answers; no dataset needed)."""

import copy
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest

from idr_engine.align import GnssAidedCalibrator
from idr_engine.fusion.deficit import GnssDeficitHandler, NavMode
from idr_engine.fusion.ekf import EKF
from idr_engine.geo import compass_deg_to_enu_rad, enu_rad_to_compass_deg, enu_to_latlon, latlon_to_enu, wrap_pi


# ---------------------------------------------------------------- geo
def test_enu_roundtrip_and_compass_conversion():
    lat, lon = 52.41, -1.51
    e, n = latlon_to_enu(lat + 0.01, lon + 0.02, lat, lon)
    lat2, lon2 = enu_to_latlon(e, n, lat, lon)
    assert abs(lat2 - (lat + 0.01)) < 1e-9 and abs(lon2 - (lon + 0.02)) < 1e-9
    assert abs(float(compass_deg_to_enu_rad(0.0)) - math.pi / 2) < 1e-12      # north
    assert abs(float(compass_deg_to_enu_rad(90.0))) < 1e-12                     # east
    assert abs(float(enu_rad_to_compass_deg(math.pi)) - 270.0) < 1e-9           # west


# ---------------------------------------------------------------- EKF
def test_ekf_dead_reckons_straight_line():
    f = EKF()
    f.initialise(0.0, 0.0, heading=0.0, speed=10.0)
    for _ in range(100):
        f.predict(omega=0.0, a_fwd=0.0, dt=0.1)
    assert abs(f.x[0] - 100.0) < 1e-6 and abs(f.x[1]) < 1e-6


def test_ekf_follows_a_circle():
    f = EKF()
    v, w = 10.0, 0.1                       # radius 100 m
    f.initialise(0.0, 0.0, heading=0.0, speed=v)
    for _ in range(int(2 * math.pi / w / 0.01)):
        f.predict(omega=w, a_fwd=0.0, dt=0.01)
    assert math.hypot(f.x[0], f.x[1]) < 2.0     # back near the start after one lap


def test_ekf_gating_rejects_jump_then_resets_when_gnss_keeps_disagreeing():
    f = EKF()
    f.initialise(0.0, 0.0, 0.0, 0.0, pos_std=3.0)
    assert not f.update_position(5000.0, 0.0, 5.0)          # a single 5 km jump is rejected
    assert not f.update_position(5000.0, 0.0, 5.0)
    assert f.update_position(5000.0, 0.0, 5.0)              # third time in a row: we drifted, re-anchor
    assert abs(f.x[0] - 5000.0) < 50.0


def test_nhc_update_observes_speed_in_turns():
    f = EKF()
    f.initialise(0.0, 0.0, 0.0, speed=5.0)
    f.P[3, 3] = 4.0
    true_v, w = 12.0, 0.2
    for _ in range(50):
        f.update_nhc(a_lat=true_v * w, omega=w)
    assert abs(f.x[3] - true_v) < 1.0


def test_zaru_learns_gyro_bias():
    f = EKF()
    f.initialise(0.0, 0.0, 0.0, 0.0)
    for _ in range(200):
        f.update_zaru(0.01)
    assert abs(f.x[4] - 0.01) < 1e-3


# ---------------------------------------------------------- deficit handler
def test_deficit_switches_in_the_same_step_and_recovers_smoothly():
    h = GnssDeficitHandler()
    for t in np.arange(0, 10, 1.0):
        h.on_fix(t, True)
        assert h.step(t) == NavMode.GNSS_AIDED
    assert h.step(10.4) == NavMode.GNSS_AIDED
    assert h.step(10.6) == NavMode.DEAD_RECKONING           # > 1.5 x interval since last fix
    h.on_fix(30.0, True)
    h.on_fix(31.0, True)
    assert h.step(31.0) == NavMode.RECOVERY
    h.start_blend(20.0, 0.0)
    offs = [h.display_offset(0.1)[0] for _ in range(12)]
    assert offs[0] < 0 and abs(offs[-1]) < 1e-9             # jump hidden, then decays to zero
    assert h.step(32.0) == NavMode.GNSS_AIDED


# ----------------------------------------------------------- calibration
def test_calibrator_learns_any_phone_orientation():
    rng = np.random.default_rng(0)
    # vehicle yaw axis expressed in an arbitrary phone frame, with a 15 % gyro scale error
    axis = np.array([0.3, 0.8, 0.52])
    axis /= np.linalg.norm(axis)
    scale = 1.15
    c = GnssAidedCalibrator()
    course, t, dt = 0.0, 0.0, 0.1
    for _ in range(60):                      # 60 GNSS intervals of 10 s
        for _ in range(100):
            w = 0.15 * math.sin(t / 7.0) + 0.05 * rng.normal()
            gyro = axis * w / scale + 0.01 * rng.normal(size=3)
            c.push_imu(gyro, dt)
            course += w * dt
            t += dt
        c.push_fix(t, float(wrap_pi(course)), 12.0)
    assert c.ready
    test_w = 0.2
    assert abs(c.yaw_rate(axis * test_w / scale) - test_w) < 0.02


# --------------------------------------------------------- features / nets
def test_streaming_features_match_batch_features():
    from idr_engine.ml.features import FeatureStream, feature_matrix
    rng = np.random.default_rng(1)
    acc = rng.normal(size=(300, 3)) + [0, 0, 9.81]
    gyr = rng.normal(size=(300, 3)) * 0.1
    batch = feature_matrix(acc, gyr)
    fs = FeatureStream()
    stream = np.stack([fs.push(a, g) for a, g in zip(acc, gyr)])
    assert np.allclose(batch, stream, atol=1e-5)


def test_numpy_networks_match_torch():
    torch = pytest.importorskip("torch")
    from idr_engine.ml.idrnet import IDRNet, NumpyIDRNet, WINDOW
    from idr_engine.ml.speedtracker import N_BLOCK, NumpySpeedTracker, SpeedTracker
    torch.manual_seed(0)
    net = IDRNet().eval()
    x = torch.randn(1, WINDOW, 8)
    ref = net(x).detach().numpy()[0]
    np_net = NumpyIDRNet({k: v.numpy().tolist() for k, v in net.state_dict().items()})
    assert np.allclose(np_net(x.numpy()[0]), ref, atol=1e-4)

    trk = SpeedTracker().eval()
    blocks = torch.randn(1, 5, N_BLOCK)
    sp, lv = trk(blocks, torch.tensor([12.0]))
    np_trk = NumpySpeedTracker({k: v.numpy().tolist() for k, v in trk.state_dict().items()})
    np_trk.reset(12.0)
    outs = [np_trk.step(b) for b in blocks.numpy()[0]]
    assert np.allclose([o[0] for o in outs], sp.detach().numpy()[0], atol=1e-4)
    assert np.allclose([o[1] for o in outs], lv.detach().numpy()[0], atol=1e-4)


# ------------------------------------------------------------ map matching
def _grid_graph(tmp: Path) -> Path:
    """Two parallel east-west roads 100 m apart plus a north-south road, written in the app format."""
    import gzip
    lat0, lon0 = 52.4, -1.5
    pts = [(0, 0), (500, 0), (0, 100), (500, 100), (250, -200), (250, 300)]
    nodes = []
    for e, n in pts:
        la, lo = enu_to_latlon(e, n, lat0, lon0)
        nodes.append([float(la), float(lo)])
    edges = [[0, 1, 0, 1, 10], [2, 3, 0, 2, 10], [4, 5, 0, 3, 10]]
    p = tmp / "g.json.gz"
    with gzip.open(p, "wt") as f:
        json.dump({"origin": [lat0, lon0], "nodes": nodes, "edges": edges, "highways": ["road"] * 15}, f)
    return p


def test_online_map_matcher_pulls_drifted_position_back_onto_the_road():
    from idr_engine.mapmatch.graph import RoadGraph
    from idr_engine.mapmatch.online import OnlineMapMatcher
    with tempfile.TemporaryDirectory() as d:
        g = RoadGraph.load(_grid_graph(Path(d)))
    mm = OnlineMapMatcher(g)
    f = EKF()
    f.initialise(100.0, 12.0, heading=0.05, speed=10.0, pos_std=8.0)   # 12 m north of road 1
    for k in range(10):
        f.predict(0.0, 0.0, 1.0)
        mm.constrain(f, float(k + 1))
    assert abs(f.x[1]) < 4.0                          # back on the road (y = 0)
    assert abs(float(wrap_pi(f.x[2]))) < math.radians(3)


# ---------------------------------------------------------------- engine
def test_engine_end_to_end_with_gnss_blackout_on_synthetic_drive():
    """Phone mounted at an odd angle, 1 Hz GNSS, then a 30 s tunnel: the engine must keep tracking."""
    from idr_engine.engine import EngineConfig, IDREngine
    rng = np.random.default_rng(3)
    lat0, lon0 = 52.4, -1.5
    R = np.array([[0.0, -1.0, 0.0], [0.6, 0.0, 0.8], [-0.8, 0.0, 0.6]])   # phone frame rotation
    eng = IDREngine(None, EngineConfig(use_zupt=False, use_nhc=False, use_ml_speed=False, use_tracker=False))
    x = y = 0.0
    psi, v, dt = 0.3, 14.0, 0.1
    truth = []
    blackout = (400.0, 430.0)
    t = 0.0
    while t < 430.0:
        w = 0.08 * math.sin(t / 15.0)
        psi += w * dt
        x += v * math.cos(psi) * dt
        y += v * math.sin(psi) * dt
        gyro_vehicle = np.array([0.0, 0.0, w])
        eng.push_imu(t, R.T @ np.array([0.0, 0.0, 9.81]) + rng.normal(0, 0.2, 3),
                     R.T @ gyro_vehicle + rng.normal(0, 0.005, 3))
        if abs(t - round(t)) < 1e-6 and not (blackout[0] <= t < blackout[1]):
            la, lo = enu_to_latlon(x + rng.normal(0, 3), y + rng.normal(0, 3), lat0, lon0)
            eng.push_gnss(t, float(la), float(lo), v, float(enu_rad_to_compass_deg(psi)), 4.0, 20)
        truth.append((t, x, y))
        t = round(t + dt, 6)
    s = eng.state()
    assert s["mode"] == "DEAD_RECKONING"
    e0, n0 = latlon_to_enu(lat0, lon0, *eng.origin)
    err = math.hypot(s["east"] - (x + float(e0)), s["north"] - (y + float(n0)))
    assert err < 0.10 * v * 30.0                  # < 10 % of the 420 m driven in the tunnel


# -------------------------------------------------------------- loader
def test_iovnbd_loader_fixes_speed_unit_and_finds_the_lag(tmp_path):
    from idr_engine.io.iovnbd import load_trip
    n = 3000
    t = np.arange(n) * 0.1
    rng = np.random.default_rng(5)
    v = np.clip(10 + np.convolve(rng.normal(0, 1, n), np.ones(80) / 8, "same"), 0, None)   # non-periodic, m/s
    lag = 37
    (tmp_path / "S-Dataset").mkdir()
    (tmp_path / "V-Dataset").mkdir()
    pd.DataFrame({
        "Time Since Start of Day (seconds)": 30000 + t, "Latitude (degrees)": 52.4 + t * 1e-5,
        "Longitude (degrees)": -1.5 + 0 * t, "Velocity (km/hr)": v * 3.6, "Heading (degrees)": 0 * t,
        "Yaw Rate (deg/sec)": 0 * t, "Indicated Longitudinal Acceleration (g)": 0 * t,
        "Indicated Lateral Acceleration (g)": 0 * t,
    }).to_csv(tmp_path / "V-Dataset" / "V-T1.csv", index=False)
    vs = np.r_[v[lag:], np.full(lag, v[-1])]
    fix_every = 10
    held = np.repeat(vs[::fix_every], fix_every)[:n]          # phone GNSS holds each fix
    pd.DataFrame({
        "GPS LATITUDE (degrees)": np.repeat((52.4 + t * 1e-5)[::fix_every], fix_every)[:n],
        "GPS LONGITUDE (degrees)": -1.5, "GPS SPEED (Kmh)": held,            # really m/s
        "TIME SINCE START (ms)": t * 1000, "ACCELEROMETER X (m/s²)": 0.0, "ACCELEROMETER Y (m/s²)": 0.0,
        "ACCELEROMETER Z (m/s²)": 9.81, "GYROSCOPE X (rad/s)": 0.0, "GYROSCOPE Y (rad/s)": 0.0,
        "GYROSCOPE Z (rad/s)": 0.0, "GPS SATELLITES IN RANGE": "20 / 24",
    }).to_csv(tmp_path / "S-Dataset" / "S-T1.csv", index=False)
    trip = load_trip("T1", tmp_path)
    assert abs(trip.lag_samples - (-lag)) <= 2
    assert trip.lag_residual_ms < 0.5
    assert trip.df["gnss_sats"].iloc[0] == 20
    assert trip.df["gnss_new_fix"].sum() < n / 5
