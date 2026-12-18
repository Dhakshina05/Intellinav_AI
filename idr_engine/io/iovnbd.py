"""IO-VNBD loader: synchronised smartphone (S) + vehicle (V) trips.

Facts established by inspecting the raw files (see docs/DATASET_NOTES.md):

* Both S and V files are logged at 10 Hz.
* The smartphone column ``GPS SPEED (Kmh)`` is actually in **m/s** (x3.6 it
  matches the VBOX velocity within ~3.5 km/h); its label is wrong.
* Smartphone GNSS fixes refresh only every ~10 s (lat/lon/speed repeat on
  the rows in between), so each fix must be used once, not 100 times.
* The V file carries a VBOX GNSS (10 Hz, 7-decimal lat/lon, Doppler speed),
  which we use as ground truth, plus a vehicle-mounted IMU (yaw rate,
  longitudinal and lateral acceleration) and wheel speeds.
* S and V rows are offset by a few seconds that differ per trip; the lag is
  estimated by matching phone GNSS speed against VBOX speed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

import numpy as np
import pandas as pd

G = 9.80665
SAMPLE_DT = 0.1

# Resolved from the repository root, so the loader works from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / "data/raw/iovnbd_sync/Synchronised V abd S datasets/Uncategorised IOVNB Dataset"

# Scenario group per trip-name prefix (folder names in the categorised set).
GROUPS = {
    "S": "Driver A",
    "M": "Driver B",
    "Y": "Driver D",
    "Vfa": "Driver E (Vf)",
    "Vta": "Driver E (Vta)",
    "Vtb": "Driver E (Vtb)",
    "Vw": "Driver E (Vw)",
}


def trip_group(trip: str) -> str:
    for prefix in sorted(GROUPS, key=len, reverse=True):
        if trip.startswith(prefix):
            return GROUPS[prefix]
    return "other"


def _norm(col: str) -> str:
    """Normalise a header: strip, collapse spaces, drop the mangled unit glyphs."""
    col = col.strip().replace("�", "").replace("²", "")
    col = re.sub(r"\s+", " ", col)
    return col.upper()


def _find(cols: dict[str, str], *patterns: str) -> str | None:
    for pat in patterns:
        rx = re.compile(pat)
        for norm, orig in cols.items():
            if rx.search(norm):
                return orig
    return None


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1", low_memory=False)
    return df


@dataclass
class Trip:
    name: str
    group: str
    df: pd.DataFrame                     # standardised columns, 10 Hz, aligned
    lag_samples: int = 0                 # S shifted by this many rows to match V
    lag_residual_ms: float = float("nan")  # mean |phone GNSS speed - VBOX speed| after alignment
    notes: list[str] = field(default_factory=list)

    @property
    def aligned_ok(self) -> bool:
        return bool(np.isfinite(self.lag_residual_ms) and self.lag_residual_ms < 2.0)

    @property
    def duration_s(self) -> float:
        return float(len(self.df) * SAMPLE_DT)

    @property
    def distance_m(self) -> float:
        return float(np.nansum(self.df["gt_speed"].to_numpy()) * SAMPLE_DT)


def standardise_phone(raw: pd.DataFrame) -> pd.DataFrame:
    cols = {_norm(c): c for c in raw.columns}

    def col(*pats):
        c = _find(cols, *pats)
        return pd.to_numeric(raw[c], errors="coerce").to_numpy(float) if c else np.full(len(raw), np.nan)

    out = pd.DataFrame({
        "phone_t": col(r"^TIME SINCE START") / 1000.0,
        "acc_x": col(r"^ACCELEROMETER X"), "acc_y": col(r"^ACCELEROMETER Y"), "acc_z": col(r"^ACCELEROMETER Z"),
        "grav_x": col(r"^GRAVITY X"), "grav_y": col(r"^GRAVITY Y"), "grav_z": col(r"^GRAVITY Z"),
        # Categorised files label gyro axes Yaw/Pitch/Roll but they are device X/Y/Z.
        "gyro_x": col(r"^GYROSCOPE X", r"^GYROSCOPE YAW"),
        "gyro_y": col(r"^GYROSCOPE Y\b", r"^GYROSCOPE PITCH"),
        "gyro_z": col(r"^GYROSCOPE Z", r"^GYROSCOPE ROLL"),
        "mag_x": col(r"^MAGNETIC FIELD X"), "mag_y": col(r"^MAGNETIC FIELD Y"), "mag_z": col(r"^MAGNETIC FIELD Z"),
        "gnss_lat": col(r"^GPS LATITUDE"), "gnss_lon": col(r"^GPS LONGITUDE"),
        "gnss_alt": col(r"^GPS ALTITUDE"),
        "gnss_speed": col(r"^GPS SPEED"),          # m/s despite the "(Kmh)" label
        "gnss_course_deg": col(r"^GPS ORIENTATION"),
        "gnss_accuracy": col(r"^GPS ACCURACY"),
    })
    sats_col = _find(cols, r"^GPS SATELLITES")
    if sats_col:
        sats = raw[sats_col].astype(str).str.split("/").str[0]
        out["gnss_sats"] = pd.to_numeric(sats, errors="coerce").to_numpy(float)
    else:
        out["gnss_sats"] = np.nan

    lat, lon, spd = out["gnss_lat"].to_numpy(), out["gnss_lon"].to_numpy(), out["gnss_speed"].to_numpy()
    changed = np.r_[True, (np.diff(lat) != 0) | (np.diff(lon) != 0) | (np.diff(spd) != 0)]
    out["gnss_new_fix"] = (changed & np.isfinite(lat) & np.isfinite(lon)).astype(np.int8)
    return out


def standardise_vehicle(raw: pd.DataFrame) -> pd.DataFrame:
    cols = {_norm(c): c for c in raw.columns}

    def col(*pats):
        c = _find(cols, *pats)
        return pd.to_numeric(raw[c], errors="coerce").to_numpy(float) if c else np.full(len(raw), np.nan)

    return pd.DataFrame({
        "t": col(r"^TIME SINCE START OF DAY"),
        "gt_lat": col(r"^LATITUDE"), "gt_lon": col(r"^LONGITUDE"),
        "gt_speed": col(r"^VELOCITY \(KM") / 3.6,
        "gt_heading_deg": col(r"^HEADING"),
        "veh_yaw_rate": np.radians(col(r"^YAW RATE")),
        "veh_ax": col(r"^INDICATED LONGITUDINAL ACC") * G,
        "veh_ay": col(r"^INDICATED LATERAL ACC") * G,
        "veh_speed": col(r"^INDICATED VEHICLE SPEED") / 3.6,
        "wheel_fl": col(r"^WHEEL SPEED FRONT LEFT"), "wheel_fr": col(r"^WHEEL SPEED FRONT RIGHT"),
        "wheel_rl": col(r"^WHEEL SPEED REAR LEFT"), "wheel_rr": col(r"^WHEEL SPEED REAR RIGHT"),
        "steering_deg": col(r"^STEERING ANGLE"),
        "brake": col(r"^BRAKE POSITION"),
        "engine_rpm": col(r"^ENGINE SPEED"),
    })


def estimate_lag(phone_speed: np.ndarray, gt_speed: np.ndarray, max_lag: int = 1800) -> tuple[int, float]:
    """Return (lag, residual) so that phone[i + lag] matches gt[i].

    Phone GNSS speed is a 0.1 Hz step signal, so only rows with a new fix are
    compared. Coarse search in steps of 5 rows, then refine to 1 row.
    """
    n = min(len(phone_speed), len(gt_speed))
    ps, gs = phone_speed[:n], gt_speed[:n]

    def cost(lag: int) -> float:
        if lag >= 0:
            a, b = ps[lag:], gs[: n - lag]
        else:
            a, b = ps[: n + lag], gs[-lag:]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 5:
            return float("inf")
        return float(np.mean(np.abs(a[m] - b[m])))

    max_lag = max(5, min(max_lag, n // 2))
    coarse = min(range(-max_lag, max_lag + 1, 5), key=cost)
    best = min(range(coarse - 5, coarse + 6), key=cost)
    return best, cost(best)


def _phone_speed_at_fixes(phone: pd.DataFrame) -> np.ndarray:
    spd = phone["gnss_speed"].to_numpy().copy()
    # Phone speed repeats between fixes; evaluate the lag on the fix rows only,
    # shifted to the middle of the hold so the step lag does not bias it.
    out = np.full(len(spd), np.nan)
    out[phone["gnss_new_fix"].to_numpy() == 1] = spd[phone["gnss_new_fix"].to_numpy() == 1]
    return out


def load_trip(name: str, root: Path | str = DEFAULT_ROOT) -> Trip:
    root = Path(root)
    s_path = root / "S-Dataset" / f"S-{name}.csv"
    v_candidates = [root / "V-Dataset" / f"V-{name}.csv", root / "V-Dataset" / f"V-{name[0].lower()}{name[1:]}.csv"]
    v_path = next((p for p in v_candidates if p.is_file()), None)
    if not s_path.is_file() or v_path is None:
        raise FileNotFoundError(f"Trip {name}: missing S or V file under {root}")

    phone = standardise_phone(_read(s_path))
    veh = standardise_vehicle(_read(v_path))
    notes: list[str] = []

    lag, resid = estimate_lag(_phone_speed_at_fixes(phone), veh["gt_speed"].to_numpy())
    if lag >= 0:
        phone = phone.iloc[lag:].reset_index(drop=True)
    else:
        veh = veh.iloc[-lag:].reset_index(drop=True)
    n = min(len(phone), len(veh))
    df = pd.concat([veh.iloc[:n].reset_index(drop=True), phone.iloc[:n].reset_index(drop=True)], axis=1)

    # The phone logger's own clock sometimes jumps (S3b, Y1, M, ...). Each piece
    # between jumps can be offset differently from the vehicle, so re-align every
    # piece on its own and keep the pieces as separate segments.
    phone_cols = list(phone.columns)
    pt = df["phone_t"].to_numpy()
    dp = np.diff(pt)
    pbreaks = list(np.where(~((dp > 0) & (dp <= 0.5)))[0] + 1)
    if pbreaks:
        edges = [0, *pbreaks, len(df)]
        pieces = []
        for pid, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            if b - a < 300:                      # < 30 s: too short to align, drop
                continue
            sub = df.iloc[a:b].reset_index(drop=True)
            L, res = estimate_lag(_phone_speed_at_fixes(sub[phone_cols]), sub["gt_speed"].to_numpy(), max_lag=600)
            if not np.isfinite(res) or res > 2.0:
                notes.append(f"piece {pid} (rows {a}-{b}) dropped: phone/VBOX do not align")
                continue
            v_part = sub.drop(columns=phone_cols)
            p_part = sub[phone_cols]
            if L >= 0:
                p_part = p_part.iloc[L:].reset_index(drop=True)
            else:
                v_part = v_part.iloc[-L:].reset_index(drop=True)
            m = min(len(v_part), len(p_part))
            piece = pd.concat([v_part.iloc[:m].reset_index(drop=True), p_part.iloc[:m].reset_index(drop=True)], axis=1)
            piece["phone_piece"] = pid
            pieces.append(piece)
        notes.append(f"phone clock jumps at rows {pbreaks[:5]}: {len(pieces)} pieces re-aligned separately")
        df = pd.concat(pieces, ignore_index=True)
    else:
        df["phone_piece"] = 0

    # Master clock = VBOX time since start of day; make it start at 0.
    t = df["t"].to_numpy()
    bad_t = ~np.isfinite(t)
    if bad_t.any():
        notes.append(f"{int(bad_t.sum())} rows without VBOX time were interpolated")
        idx = np.arange(len(t))
        t = np.interp(idx, idx[~bad_t], t[~bad_t])
    df["t"] = t - t[0]

    # Split points where the clock jumps or resets (never re-sort rows).
    dt = np.diff(df["t"].to_numpy())
    piece = df["phone_piece"].to_numpy()
    breaks = np.where((dt <= 0) | (dt > 0.5) | (np.diff(piece) != 0))[0] + 1
    seg = np.zeros(len(df), dtype=int)
    for b in breaks:
        seg[b:] += 1
    df["segment"] = seg
    if len(breaks):
        notes.append(f"{len(breaks)} time discontinuities -> {len(breaks) + 1} segments")

    gt_ok = np.isfinite(df["gt_lat"]) & np.isfinite(df["gt_lon"]) & (df["gt_lat"].abs() > 1e-6)
    df["gt_valid"] = gt_ok.astype(np.int8)

    return Trip(name=name, group=trip_group(name), df=df, lag_samples=int(lag),
                lag_residual_ms=float(resid), notes=notes)


def list_trips(root: Path | str = DEFAULT_ROOT) -> list[str]:
    root = Path(root)
    return sorted(p.stem[2:] for p in (root / "S-Dataset").glob("S-*.csv"))


def segments(trip: Trip, min_len_s: float = 30.0) -> list[pd.DataFrame]:
    """Continuous pieces of a trip (no clock jumps) at least ``min_len_s`` long."""
    out = []
    for _, g in trip.df.groupby("segment"):
        if len(g) * SAMPLE_DT >= min_len_s:
            out.append(g.reset_index(drop=True))
    return out
