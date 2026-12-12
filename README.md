# IntelliNav AI – Intelligent Dead Reckoning System for Seamless Navigation

**IntelliNav AI** is a final-year engineering web application built with **Python Flask** and **Bootstrap 5**. It is designed to estimate vehicle movement during GPS/GNSS outages using smartphone IMU sensor data (accelerometer and gyroscope) and fuse GNSS + inertial estimates upon signal recovery.

> **Current Build Status:** **All 8 Phases Complete** (Flask backend, 10-page UI, IO-VNBD loader, IMU denoising & alignment, trip-split ML speed prediction, inertial dead reckoning, 5-state EKF GNSS/INS fusion, OpenStreetMap Viterbi map matching with Leaflet, and ground-truth performance benchmarking).  
> No synthetic predictions, unmeasured accuracy numbers, or assumed IO-VNBD column names are included.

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

## Implemented Website Pages (10 Routes)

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
| 10 | About Project | `/about` | Active (Methodology, safeguards, tech stack) |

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
