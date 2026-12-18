# IntelliNav AI – Intelligent Dead Reckoning System for Seamless Navigation

**IntelliNav AI** is a final-year engineering web application built with **Python Flask** and **Bootstrap 5**. It is designed to estimate vehicle movement during GPS/GNSS outages using smartphone IMU sensor data (accelerometer and gyroscope) and fuse GNSS + inertial estimates upon signal recovery.

> **Current Build Status:** v2 edge engine, Android app and benchmark added (see below). Original v1 pipeline: **All 8 Phases Complete** (Flask backend, 10-page UI, IO-VNBD loader, IMU denoising & alignment, trip-split ML speed prediction, inertial dead reckoning, 5-state EKF GNSS/INS fusion, OpenStreetMap Viterbi map matching with Leaflet, and ground-truth performance benchmarking).  
> No synthetic predictions, unmeasured accuracy numbers, or assumed IO-VNBD column names are included.

---

## v2: AI dead-reckoning edge engine, Android app and benchmark

This branch completes the SIH problem statement end to end:

| SIH deliverable | Where |
|---|---|
| Edge-deployable engine for any IMU (phone, external, 200 Hz FOG) | `idr_engine/`, `idr` CLI, `configs/sensors/*.yaml`, `Dockerfile` |
| Mobile app (any phone, any mounting) | `mobile/` (Flutter, Android), Dart port of the engine |
| Automatic phone-to-vehicle alignment | online GNSS-aided calibration (`idr_engine/align.py`) |
| AI-based GNSS+INS fusion | IDRNet (speed + uncertainty, stationary, pothole, phone handling) + AI outage speed tracker feeding an EKF with ZUPT/ZARU/NHC |
| Seamless GNSS-deficit handling | `fusion/deficit.py`: GNSS_AIDED → DEAD_RECKONING → RECOVERY in the same filter step, display blending |
| Offline map matching inside the filter | `mapmatch/` (offline OSM graph, topology-aware constraint) |
| Position plots, metrics, model cards | `results/` (`idr bench`), website **Benchmark** page |

### Results (held-out test trips, 628 outages per setup, VBOX ground truth)

Median drift as % of distance travelled during the GNSS outage (target: under 10 %):

| Setup | 10 s | 30 s | 60 s | 120 s | 50 m | 1 km | 1 km at 50-70 km/h* |
|---|---|---|---|---|---|---|---|
| Baseline: gyro + last GNSS speed (phone) | 21.3 | 29.8 | 29.9 | 40.0 | 19.8 | 35.9 | 40.6 |
| **Phone: full engine (AI + map)** | 16.9 | 13.7 | 11.6 | 17.5 | 16.9 | 14.1 | 21.6 |
| **Vehicle-grade IMU: full engine + map** | 10.7 | **9.3** | **6.1** | 10.5 | 13.0 | **9.9** | 11.9 |

\* only 9 outages fell in the 50-70 km/h band, so this column is indicative.

Honest reading: the engine halves the phone drift, and with a vehicle-grade IMU the median meets the 10 % target for 1 km and 30 to 60 s outages, though not in every single outage (46 to 58 % of individual outages are under 10 %). The phone IMU in IO-VNBD does not reach the target. Its GNSS is logged only every ~10 s, which limits calibration, and the 50 m / under-5 m target is not met by either sensor. Full tables: `results/summary.csv`, `results/per_trip.csv`, `results/MODEL_CARDS.md`.

Engine cost on an Apple M1 (Python, one core): 45 µs per sample at 200 Hz, 110× real time. The Dart engine reproduces the Python engine to 2 µm on a real trip (`mobile/test`).

### Quick start (macOS / Linux; Windows: use `.venv\Scripts\python`)

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
bash scripts/fetch_iovnbd.sh                                   # IO-VNBD Synchronised V+S set (~200 MB)
.venv/bin/python -m pytest -q                                  # unit, web, parity and regression tests
.venv/bin/idr bench --split test                               # regenerate results/
.venv/bin/idr run --imu my_log.csv --sensor-config configs/sensors/fog_200hz.yaml --outage 120:180 --out track.csv
.venv/bin/idr throughput --rates 10 100 200
```

Mobile app: `cd mobile && flutter test && flutter build apk --release` (needs JDK 17). The app's **Replay** mode plays an IO-VNBD trip with a **Simulate tunnel** button; **Live** mode uses the phone's accelerometer, gyroscope and GNSS, with the bundled offline **Chennai** road map (`python scripts/build_osm_graph.py --city chennai`; add other cities to `CITIES` in that script).

Team guide (what changed, step-by-step testing, demo script): [`docs/GUIDE.md`](docs/GUIDE.md).

Retraining: `idr train all`, then `python scripts/export_mobile_assets.py` to copy the models into the app and refresh its golden vectors.

---

## Project Structure

```text
IntelliNav_AI/
├── app.py                      # Flask server entry point
├── config.py                   # Environment configs (development, testing, production)
├── requirements.txt            # Python dependencies
├── README.md                   # Setup, run, and roadmap documentation
├── intellinav/
│   ├── __init__.py             # create_app() factory & 400/404/413/500 error handlers
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── pages.py            # All 10 web page routes + navigation metadata
│   │   └── api.py              # /api/health, /api/modules, /api/system/validate-request
│   ├── services/               # Placeholder package for Phase 2–8 scientific modules
│   ├── static/
│   │   ├── css/main.css        # Responsive dashboard & sidebar styling
│   │   └── js/main.js          # Sidebar toggle, live /api/health & validator UI
│   └── templates/
│       ├── base.html           # Shared Bootstrap 5 shell
│       ├── partials/           # Navbar, sidebar, flash messages, pending banner
│       ├── pages/              # All 10 page templates
│       └── errors/             # 404 and 500 error templates
├── data/
│   ├── raw/                    # Raw dataset files (IO-VNBD in Phase 2)
│   ├── processed/              # Preprocessed sensor files
│   └── uploads/                # User-uploaded sensor logs
├── models/                     # Saved Joblib ML models (Phase 4+)
└── tests/
    └── test_phase1_app.py      # Phase 1 automated unit & route tests
```

---

## Implemented Website Pages (14 Routes)

| # | Page | Route | Phase 1 Status |
|---|------|-------|----------------|
| 1 | Home | `/` | Active (Hero, KPIs, live diagnostics, roadmap) |
| 2 | Navigation Dashboard | `/dashboard` | Shell ready (Standby telemetry, API validator) |
| 3 | Dataset Upload & Inspection | `/dataset` | **Active (Phase 2)** — Upload `.csv`/`.txt`/`.json`, inspect actual columns, or fetch IO-VNBD trips |
| 4 | IMU Sensor Monitoring | `/imu-monitoring` | **Active (Phase 3)** — Noise/vibration filtering, gyro bias, tilt alignment, Plotly charts |
| 5 | AI Speed Prediction | `/speed-prediction` | **Active (Phase 4)** — Trip-split ML training, Joblib persistence, IMU-only inference |
| 6 | Dead Reckoning | `/dead-reckoning` | **Active (Phase 5)** — Outage simulation, ENU propagation, 2D trajectory & drift plots |
| 7 | GNSS & INS Sensor Fusion | `/sensor-fusion` | **Active (Phase 6)** — 5-state EKF fusing IMU, ML speed, and GNSS recovery fixes |
| 8 | OpenStreetMap Map Matching | `/map-matching` | **Active (Phase 7)** — Overpass road network + Viterbi HMM snapping + Leaflet map |
| 9 | Performance Analysis | `/performance` | **Active (Phase 8)** — Ground-truth RMSE/MAE/P95, outage stress sweep, JSON/CSV export |
| 10 | AI Edge Engine | `/edge-engine` | **Active (v2)** — run `idr_engine` on any trip with a GNSS blackout, phone or vehicle IMU, map on/off |
| 11 | Calibration & AI Fusion | `/calibration-ai` | **Active (v2)** — online mounting calibration, AI speed with uncertainty, stop/bump/handling detection |
| 12 | Outage Benchmark | `/benchmark` | **Active (v2)** — held-out test results, plots, per-trip table, throughput |
| 13 | Downloads | `/downloads` | **Active (v2)** — APK, models, results |
| 14 | About Project | `/about` | Active (Methodology, safeguards, tech stack) |

---

## Exact Setup & Run Commands (Windows PowerShell)

### 1. Create and activate a virtual environment (recommended)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies
```powershell
pip install -r requirements.txt
```

### 3. Run the automated test suite (Phases 1–8)
```powershell
python -m unittest discover -s tests -v
```

### 4. Start the Flask development server

Configure the single administrator account before starting the website. Do not commit these values or share the administrator password:
```powershell
$env:SECRET_KEY = (python -c "import secrets; print(secrets.token_hex(32))")
$env:ADMIN_USERNAME = "admin"
$env:ADMIN_PASSWORD_HASH = (python -c "import getpass; from werkzeug.security import generate_password_hash; print(generate_password_hash(getpass.getpass('Admin password: ')))")
```

The application refuses to start with authentication enabled if the signing key or password hash is missing. All authenticated browser sessions use the same administrator workspace; do not share the credentials. The built-in Flask server is for local development only. Use a production WSGI server behind HTTPS for deployment.

Each sign-in starts with no selected trip. Upload or inspect a file, confirm its column mapping, and configure it before trip analysis is available. When switching to a newly configured trip, previous derived outputs and model artifacts are preserved under `data/processed/history/` and are not reused for the new analysis. **Clear trip** hides the current trip for the browser session without deleting its source file. The top bar's clock is local system time; dataset timestamps are shown only with selected trip data.

```powershell
python app.py
```
Then sign in at: **http://127.0.0.1:5000/login**

The automated test configuration disables authentication intentionally. Production and development configurations require the environment variables above.
Versioned CSS and JavaScript assets are cached immutably by browsers. Bump `APP_VERSION` in `config.py` whenever changing those assets so clients fetch the updated files.

---

## Inspected IO-VNBD Findings (Phase 2)
Inspecting `https://github.com/onyekpeu/IO-VNBD` directly confirmed:
- Repository root contains `Synchronised V abd S datasets/` and `Unsynchronised V and S Dataset/`, with CSV files stored in Git LFS (`media.githubusercontent.com`).
- Smartphone (`S-Dataset`) CSVs contain 24 columns at ~10 Hz (including leading/trailing header spaces, `TIME SINCE START (ms)`, `GPS SPEED (Kmh)`, `GPS SATELLITES IN RANGE` formatted like `27 / 28`, and either `GYROSCOPE X/Y/Z (rad/s)` in uncategorised files or `GYROSCOPE Yaw/Pitch/Roll (rad/s)` in categorised files).
- Vehicle (`V-Dataset`) CSVs contain 29 CAN/VBOX columns.
- Therefore, [dataset_loader.py](intellinav/services/dataset_loader.py) inspects every file's actual headers and lets the user verify or customize column mappings and units before saving `data/processed/active_dataset.json`.

---

## Implemented Scientific Pipeline (Phases 3–8)
- **Phase 3:** IMU preprocessing, optional compass-to-GNSS-course mount-yaw calibration, and shock-like vibration diagnostics. Flagged events suppress the corresponding ML speed update in fusion; vibration events are not pothole labels.
- **Phase 4:** Trip-split ML speed estimation (Scikit-learn + Joblib) using IMU-only outage features. The displayed ensemble spread is uncalibrated and is not a confidence interval.
- **Phase 5:** Inertial dead reckoning and simulated GNSS outage propagation.
- **Phase 6:** Extended Kalman Filter (EKF) GNSS/INS fusion and recovery. Speed-measurement variance can incorporate the speed model's uncalibrated ensemble spread. The planar model assumes zero lateral velocity by construction; it does not apply an independent lateral-velocity sensor update.
- **Phase 7:** OpenStreetMap road-network matching with a heading-aware Viterbi HMM and a Leaflet visualization with recorded-track playback.
- **Phase 8:** Ground-truth performance benchmarking (RMSE, MAE, P95, outage duration sweep, JSON/CSV export).

### Website-only operating boundary
This application processes uploaded or locally available datasets in a Flask website. The map vehicle marker replays a recorded trajectory; it is not a live phone connection. The current site is not a native mobile app and does not provide on-phone/edge processing, a guaranteed 10 Hz streaming loop, or millisecond GNSS handover. Compass yaw calibration is an optional fixed mount-offset estimate from an initial moving calibration window, not continuous phone-orientation tracking. Validate model performance on held-out trips before making accuracy claims.
