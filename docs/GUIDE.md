# IntelliNav AI v2: what changed, how to test it, how to present it

This guide is for the whole team. Part 1 explains what changed and why, in plain words. Part 2 is a step-by-step test checklist. Part 3 is a ready-made demo script for the judges.

Branch: `feature/complete-idr-solution` · Pull request: https://github.com/Dhakshina05/Intellinav_AI/pull/1 · Technical report: https://claude.ai/artifact/4rT1MnzZ3hboXPegDuByiE

---

## Part 1 · What changed

### The short version

Before, IntelliNav AI was a website that replayed IO-VNBD trips. Its dead reckoning drifted 44 to 110 % of the distance during GNSS outages, and it had no app and no edge engine.

Now it has:

1. **An AI dead-reckoning engine** (`idr_engine/`) that runs live, sample by sample, on a phone, an edge box or a server.
2. **An Android app** (`mobile/`) that runs the same engine on the phone, with a "Simulate tunnel" button.
3. **Three new website pages:** Edge Engine, Calibration & AI, Benchmark (plus Downloads).
4. **An honest benchmark** on trips the AI never saw during training, scored against the VBOX ground truth.

### Before and after

| Area | Before | After |
| --- | --- | --- |
| Drift during outages (phone) | 44 to 110 % of distance | 11.6 to 17.5 % (median, 30 s to 1 km) |
| Drift during outages (vehicle-grade IMU) | not measured | 6.1 to 10.5 % (median, 30 s to 1 km) |
| Speed during outages | Random Forest on rolling stats, R² 0.34 | GRU speed tracker anchored to the last GNSS speed |
| Phone mounting | assumed known | learnt automatically while driving (any angle) |
| GNSS loss handling | after-the-fact | instant switch: GNSS → dead reckoning → recovery, no icon jump |
| Map matching | online Overpass, after the trip, +0.1 % | offline road graph inside the filter, live |
| Mobile app | none | Flutter Android app, offline maps (incl. Chennai) |
| Edge engine | none | `idr` command, Docker, any IMU rate 10 to 200+ Hz |
| Tests | Flask page tests | 67 Python tests, regression gate, Flutter parity tests, CI |

### What changed, area by area

**1. Data loading (fixes real bugs)**
- Loads the synchronised IO-VNBD phone (S) and vehicle (V) data together, so the VBOX position can be used as ground truth.
- Fixed: speed was in the wrong unit; timestamps were re-sorted (scrambling trip S3b); each 1 Hz GPS fix was fused 10 times; the evaluator read keys that did not exist; map matching peeked at the reference GPS.
- The phone's clock sometimes jumps mid-trip. The loader now splits the trip there and re-aligns each piece.
- Trips are split into train / validation / test (`idr_engine/eval/splits.json`). Test trips are never used for training or tuning.

**2. Automatic phone mounting (calibration)**
- The engine learns which gyro axes give the car's turn rate by comparing them with GNSS course changes (recursive least squares). Works for any phone angle.
- If the phone is knocked in its holder, it notices and re-learns.
- Until calibration is trusted, the engine stays cautious (no gyro-bias learning, wider heading uncertainty).

**3. The AI models**
- **IDRNet** (about 20k parameters): from a 10 s IMU window it outputs speed with its own uncertainty, the chance the car is stopped, the chance of a pothole or bump, and the chance the phone is being handled.
- **Outage speed tracker** (GRU): starts from the last GNSS speed and updates once a second from the IMU. This is the biggest accuracy gain.
- Both models ship as small JSON weight files (no TensorFlow or PyTorch needed on the phone) and as ONNX.

**4. AI-based fusion (EKF)**
- State: position, heading, speed, gyro bias, accelerometer bias.
- The AI's uncertainty becomes the filter's measurement noise: the filter trusts the AI less when the AI is unsure.
- Stop detection (ZUPT/ZARU), outlier gating on every update, and an automatic reset if a trusted sensor keeps disagreeing (this fixed divergence after a 4 km GPS jump on trip Vtb1).

**5. GNSS deficit handler**
- Modes: `GNSS_AIDED` → `DEAD_RECKONING` → `RECOVERY` → `GNSS_AIDED`.
- Switches in the same filter step the fix goes stale (under 1 ms). Rejects poor, stale or jumpy fixes.
- On recovery, the correction is blended over 1 s so the icon never jumps.

**6. Offline map matching inside the filter**
- Road graphs are built once from OpenStreetMap and shipped with the app, so no internet is needed while driving.
- During an outage, the engine snaps to the most likely road (distance, heading and road connections) and feeds the road's direction and position back into the filter.
- **Chennai city pack:** `data/osm/city_chennai.json.gz`, bundled in the app. Live mode picks it automatically when you are in Chennai. Build other cities with `python scripts/build_osm_graph.py --city <name>` after adding the city's box to `CITIES` in that script.

**7. Edge engine packaging**
- `pip install -e .` gives the `idr` command: `idr run`, `idr bench`, `idr throughput`, `idr train`, `idr export`.
- Any IMU is described by a YAML file (axes, units, rate): `configs/sensors/iovnbd_phone.yaml`, `iovnbd_vehicle.yaml`, `fog_200hz.yaml`.
- Speed on a Mac M1: 45 µs per sample at 200 Hz, 110× faster than real time.
- `Dockerfile` for edge boxes (Jetson, Raspberry Pi, any Linux).

**8. Android app (Flutter)**
- The whole engine is rewritten in Dart. It matches the Python engine to 2 µm over a real trip with a 60 s outage (checked by a test).
- **Replay mode:** plays the bundled trip Vta17 at 1×, 5× or 20×. **Simulate tunnel** cuts GNSS; the banner turns amber, an uncertainty circle grows, and at the exit the app shows the drift percentage.
- **Live mode:** uses the phone's accelerometer, gyroscope and GPS, with the Chennai offline map.
- Status sheet (sliders icon, top right): calibration progress, AI outputs, mode, filter timing.

**9. Website**
- **Edge Engine:** choose a trip, a blackout start and length, phone or vehicle IMU, map on or off; see the track and the drift.
- **Calibration & AI:** watch calibration converge and see the AI speed (with its uncertainty band) against the ground truth, plus stop / bump / handling detection.
- **Benchmark:** all results tables and plots. **Downloads:** APK, models, results.

**10. Tests and CI**
- Engine unit tests with synthetic drives (circle, figure-8, tunnel with turns), web tests, Python/numpy model parity.
- Regression gate: fails if drift on two test trips gets more than 10 % worse than `results/regression_baseline.json`.
- Flutter tests check the Dart engine against Python golden vectors.
- GitHub Actions runs everything on every push.

### Results (held-out test trips)

Median drift as % of the distance driven during the GNSS outage. 7 test trips the AI never saw, 105 random outages per setting, scored against VBOX ground truth. Target: under 10 %.

| Setup | 10 s | 30 s | 60 s | 120 s | 50 m | 1 km | 1 km at 50-70 km/h* |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Old approach: gyro + last GNSS speed (phone) | 21.3 | 29.8 | 29.9 | 40.0 | 19.8 | 35.9 | 40.6 |
| AI speed tracker only (phone) | 16.8 | 19.7 | 20.8 | 21.8 | 16.0 | 20.2 | 21.8 |
| **Phone: full engine (AI + map)** | 16.9 | 13.7 | 11.6 | 17.5 | 16.9 | 14.1 | 21.6 |
| **Vehicle-grade IMU: full engine + map** | 10.7 | **9.3** | **6.1** | 10.5 | 13.0 | **9.9** | 11.9 |

\* Only 9 of the 1 km outages happened at 50-70 km/h, so treat that column as indicative.

In metres (median): over a 50 m outage the error is 8.6 m (phone) and 6.5 m (vehicle IMU); over 1 km it is 141 m (phone) and 99 m (vehicle IMU).

Engine speed on a Mac M1 (Python, one core): 380 µs per sample at 10 Hz, 65 µs at 100 Hz, 45 µs at 200 Hz (110× faster than real time).

**How to read this honestly**
- The engine roughly **halves phone drift** compared with the old approach (1 km: 35.9 % → 14.1 %).
- With a **vehicle-grade IMU**, the median meets the 10 % target for 30 s, 60 s and 1 km outages. It is just above it for 10 s and 120 s.
- A median is not a guarantee: with the vehicle IMU, 46 to 58 % of individual outages are under 10 %; with the phone, 29 to 44 %.
- The **phone IMU does not meet the 10 % target yet.** The public dataset logs phone GPS only every ~10 s, which slows calibration; real phones give 1 Hz.
- **Under 5 m over 50 m** and **under 100 m over 1 km at 60 km/h** are not met yet (6.5 m and 119 m with the vehicle IMU).
- Full tables: `results/summary.csv`, `results/per_trip.csv`, `results/MODEL_CARDS.md`.

---

## Part 2 · How to test it

Do the steps in order. Each step says what you should see. Commands are for macOS or Linux (on Windows use `.venv\Scripts\python` instead of `.venv/bin/python`).

### Step 0 · One-time setup (about 15 minutes)

1. Get the code:
   ```bash
   git clone https://github.com/Dhakshina05/Intellinav_AI.git
   cd Intellinav_AI
   git checkout feature/complete-idr-solution
   ```
2. Create a Python 3.12 environment and install:
   ```bash
   python3.12 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   .venv/bin/pip install -e .
   ```
3. Download the IO-VNBD synchronised dataset (about 200 MB):
   ```bash
   bash scripts/fetch_iovnbd.sh
   ```
   You should see the trips under `data/raw/iovnbd_sync/`.
4. Download the offline maps for the test trips (needs internet, a few minutes):
   ```bash
   .venv/bin/python scripts/build_osm_graph.py
   ```

### Step 1 · Automated tests (2 minutes)

```bash
.venv/bin/python -m pytest -q
```
✅ Expect: all tests pass (a few are skipped only if the dataset is missing).

### Step 2 · The benchmark (about 10 minutes)

```bash
.venv/bin/idr bench --split test
```
✅ Expect: a results table in the terminal and fresh files in `results/` (`summary.csv`, `metrics.json`, `plots/*.png`, `tracks.html`). The numbers should match Part 1.

Open `results/tracks.html` in a browser to see real tracks with the outage drawn on the map.

### Step 3 · The edge engine on any IMU (1 minute)

```bash
.venv/bin/idr throughput --rates 10 100 200
```
✅ Expect: microseconds per sample and a real-time factor far above 1× at every rate.

### Step 4 · The website (5 minutes)

1. Set a signing key and an admin account (do not share or commit these):
   ```bash
   export SECRET_KEY=$(python3 -c "import secrets; print(secrets.token_hex(32))")
   export ADMIN_USERNAME=admin
   export ADMIN_PASSWORD_HASH=$(.venv/bin/python -c "import getpass; from werkzeug.security import generate_password_hash; print(generate_password_hash(getpass.getpass('Admin password: ')))")
   .venv/bin/python app.py
   ```
2. Open http://127.0.0.1:5000/login and sign in.
3. **Edge Engine** page: trip `Vw14b`, blackout start 240 s, length 60 s, Phone IMU, map on → **Run engine**.
   ✅ Expect: the orange engine track follows the grey truth through the blackout; drift shown as a percentage.
4. Same page, switch IMU to **Vehicle-grade IMU** and run again. ✅ Expect: lower drift.
5. **Calibration & AI** page: trip `Vw14b` → **Run**.
   ✅ Expect: "Calibration trusted after" about 100 s; the blue AI speed follows the grey ground truth.
6. **Benchmark** page: ✅ Expect: the results tables and plots from Step 2.

### Step 5 · The Android app in the emulator (15 minutes)

Needs Flutter 3.x and the Android SDK (Android Studio installs both).

1. Build and install:
   ```bash
   cd mobile
   flutter test
   flutter build apk --release
   ```
   ✅ `flutter test`: "All tests passed!" (this includes the Dart vs Python check).
2. Start an emulator (Android Studio → Device Manager → Play), then:
   ```bash
   adb install -r build/app/outputs/flutter-apk/app-release.apk
   ```
3. **Replay test:** open IntelliNav AI → **Replay** → ▶ (5×).
   ✅ Green banner "GNSS + AI fusion", blue GPS dots, orange track on the road.
4. **Tunnel test:** tap **Simulate tunnel**.
   ✅ Banner turns amber "GNSS lost: AI dead reckoning"; uncertainty circle grows; bottom text counts metres driven without GNSS.
   Tap **Exit tunnel** after 30 to 60 s.
   ✅ Banner returns to green without the icon jumping; bottom text shows "Last tunnel: drift X % of distance".
5. **Live test with the Chennai map:** tap **Live** → ▶, allow location. Send GPS points along a Chennai road from the emulator's ⋯ → Location → Routes, or from a terminal:
   ```bash
   adb emu geo fix 80.2354 13.0280   # longitude first, then latitude (a Chennai main road)
   adb emu geo fix 80.2356 13.0281
   adb emu geo fix 80.2358 13.0282   # ...one point per second moves the car along the road
   ```
   ✅ The Chennai roads appear (loads in about 2 s), the banner says "map: chennai", and the orange track follows the road. (The emulator's motion sensors do not move, so the dead-reckoning part needs a real phone; see Step 6.)

### Step 6 · Real phone drive test in Chennai (the one test still to do)

1. Install the APK on an Android phone (enable "Install unknown apps" for your file manager), or `adb install` over USB.
2. Mount the phone firmly in a car holder, any angle. Open the app → **Live** → ▶.
3. Drive normally for 2 to 3 minutes with a few turns, so calibration becomes trusted (status sheet shows "ready").
4. Drive through a real GNSS outage (an underpass or flyover underside), or press **Simulate tunnel** while driving on a known road for 30 to 60 s.
5. Record the screen. Note the drift shown at exit, and whether the icon stayed on the road.

Write down: phone model, mounting angle, road, outage length and drift. That table is strong evidence for the finals.

---

## Part 3 · How to present it (10-minute demo)

### Before the session (checklist)

- [ ] Laptop: website running and signed in; Edge Engine page open on `Vw14b`.
- [ ] Phone or emulator: app installed, Replay mode loaded, speed 5×.
- [ ] `results/plots/drift_phone.png` and `drift_vehicle.png` open in tabs.
- [ ] A screen recording of the Chennai drive test (from Step 6) as a backup.
- [ ] No internet needed: everything above runs offline.

### Script

| Time | Show | Say |
| --- | --- | --- |
| 0:00 to 1:00 | Title slide or app home | "When GNSS drops in tunnels, flyovers and urban canyons, navigation freezes or jumps. IntelliNav AI keeps the position moving using only the phone's own sensors, an AI model and an offline map." |
| 1:00 to 3:00 | App: Replay → ▶ → **Simulate tunnel** | "GNSS is now cut. The engine switches to AI dead reckoning in under a millisecond. The circle is the honest uncertainty. The icon stays on the road because the offline map is part of the filter." Then **Exit tunnel**: "No jump on recovery; the correction is blended. Drift: X % of distance." |
| 3:00 to 4:30 | Website: Calibration & AI | "The phone can sit at any angle. The engine learns its mounting from the first few turns. The AI estimates speed with its own uncertainty, and detects stops, potholes and phone handling, which gate the filter." |
| 4:30 to 6:30 | Website: Benchmark + drift plots | "628 random outages per setup, on trips the AI never saw, scored against VBOX ground truth. Phone drift is roughly halved against gyro plus last speed. With a vehicle-grade IMU we meet the under-10 % median for 1 km, 30 s and 60 s outages." |
| 6:30 to 8:00 | Terminal: `idr throughput` and a sensor YAML | "Same engine on an edge box. Any IMU, 10 to 200+ Hz, configured by a YAML file. 200 Hz runs 110× faster than real time on a laptop CPU." |
| 8:00 to 9:00 | Chennai drive video | "Live on Chennai roads with the offline Chennai map." |
| 9:00 to 10:00 | Limits slide | Say the limits plainly (below). Judges trust a team that knows its numbers. |

### Likely questions and honest answers

- **"Do you meet the 10 % target?"** With a vehicle-grade IMU, the median does for 1 km, 30 s and 60 s outages. With a phone IMU, not yet: about 14 % at 1 km. The public dataset logs phone GPS only every ~10 s, which slows calibration; a real phone gives 1 Hz.
- **"Under 5 m over 50 m?"** Not yet (median 6.5 m with the vehicle IMU, 8.6 m with the phone). It needs better speed at the start of the outage; the engine already accepts wheel-speed or OBD input for that.
- **"Is it overfitted?"** No: test trips were never used for training or tuning, and the split is in `splits.json`. The regression gate guards it.
- **"Does it need the internet?"** No. Maps and models are on the device.
- **"Why not TFLite?"** The networks are tiny, so a pure-Dart runtime is simpler and lets us test the app against Python to 2 µm. ONNX is also exported.
- **"FOG / 200 Hz?"** No public FOG dataset exists for this; we show 200 Hz throughput and accuracy with the vehicle IMU from the V dataset.

### Limits to state on the last slide

1. Phone-IMU drift is 12 to 17 % at 30 s to 1 km, not under 10 %; the dataset's 10 s phone GPS slows calibration.
2. Under 5 m over 50 m is not met (6.5 m vehicle IMU, 8.6 m phone). Next step: wheel-speed / OBD speed input (already supported as a speed hint).
3. No public FOG data: 200 Hz is shown as throughput; accuracy uses the V-dataset vehicle IMU.
4. Live dead reckoning is tested in the emulator only; the Chennai drive test is the next step.
5. Offline maps cover the test trip areas and Chennai; other cities need one command each.

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `IO-VNBD data not found` | Run `bash scripts/fetch_iovnbd.sh` from the repository folder. |
| Website refuses to start (SECRET_KEY / ADMIN) | Set the three variables in Step 4 first. |
| Overpass errors when building maps | The public servers get busy; run the script again later, or set `IDR_OVERPASS_URL` to another mirror. |
| Gradle "Bad CPU type" on an Apple Silicon Mac | Use an arm64 JDK 17, e.g. `export JAVA_HOME=$(/usr/libexec/java_home -v 17 -a arm64)`. |
| Emulator says not enough disk | It needs about 8 GB free. |
| App Live mode shows "no offline map here" | You are outside the bundled city packs; the engine still runs, without the map constraint. |
