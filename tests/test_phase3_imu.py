"""
Phase 3 test suite for IntelliNav AI: IMU Preprocessing, Noise Reduction & Alignment.
"""

import io
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from intellinav import create_app
from intellinav.dataset_session import DATASET_SESSION_KEY


def _build_tilted_noisy_csv(n_samples: int = 80, fs: float = 10.0, tilt_deg: float = 30.0) -> str:
    """
    Create a controlled synthetic 10 Hz smartphone IMU CSV with:
    - 30-degree mounting tilt (gravity split across Y and Z)
    - Known gyroscope zero-rate bias [0.02, -0.01, 0.015] rad/s
    - High-frequency alternating vibration noise on accelerometer X
    """
    g = 9.80665
    tilt_rad = math.radians(tilt_deg)
    gx_true = 0.0
    gy_true = g * math.sin(tilt_rad)
    gz_true = g * math.cos(tilt_rad)

    lines = ["t_ms,ax,ay,az,gx,gy,gz"]
    for i in range(n_samples):
        t_ms = int(round(i * (1000.0 / fs)))
        # Alternating +-0.25 m/s^2 high-frequency vibration on X (stationary mean = 0)
        vib = 0.25 if (i % 2 == 0) else -0.25
        ax = gx_true + vib
        ay = gy_true
        az = gz_true
        gx = 0.02
        gy = -0.01
        gz = 0.015
        lines.append(f"{t_ms},{ax:.5f},{ay:.5f},{az:.5f},{gx:.5f},{gy:.5f},{gz:.5f}")
    return "\n".join(lines) + "\n"


class TestPhase3IMUPreprocessing(unittest.TestCase):
    """Tests for IMU filtering, noise detection, gyro bias removal, and tilt alignment."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.app = create_app("testing")
        self.app.config["RAW_DATA_DIR"] = root / "raw"
        self.app.config["UPLOAD_FOLDER"] = root / "uploads"
        self.app.config["PROCESSED_DATA_DIR"] = root / "processed"
        self.app.config["MODELS_DIR"] = root / "models"
        for key in ("RAW_DATA_DIR", "UPLOAD_FOLDER", "PROCESSED_DATA_DIR", "MODELS_DIR"):
            Path(self.app.config[key]).mkdir(parents=True, exist_ok=True)
        self.client = self.app.test_client()
        with self.client.session_transaction() as browser_session:
            browser_session[DATASET_SESSION_KEY] = True

    def tearDown(self):
        self.temp_dir.cleanup()

    def _upload_and_activate_tilted_dataset(self):
        csv_text = _build_tilted_noisy_csv()
        up = self.client.post(
            "/api/dataset/upload",
            data={"file": (io.BytesIO(csv_text.encode("utf-8")), "tilted_imu.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(up.status_code, 201)
        cfg = self.client.post(
            "/api/dataset/configure",
            json={
                "source": "uploads",
                "filename": "tilted_imu.csv",
                "mapping": {
                    "timestamp": "t_ms",
                    "acc_x": "ax",
                    "acc_y": "ay",
                    "acc_z": "az",
                    "gyro_x": "gx",
                    "gyro_y": "gy",
                    "gyro_z": "gz",
                },
                "options": {"time_unit": "ms", "speed_unit": "ms", "trip_id": "tilted_01"},
            },
        )
        self.assertEqual(cfg.status_code, 200)

    def _upload_and_activate_compass_dataset(self, include_magnetometer: bool = True):
        rows = ["t_ms,ax,ay,az,gx,gy,gz,course,speed,accuracy"]
        if include_magnetometer:
            rows[0] += ",mx,my,mz"
        for i in range(100):
            row = f"{i * 100},0,0,9.80665,0,0,0,20,10,3"
            if include_magnetometer:
                # Phone +Y points 30 degrees clockwise from magnetic north;
                # the vehicle course is 20 degrees, so the yaw correction is +10 degrees.
                row += ",-25,43.30127,-40"
            rows.append(row)
        csv_text = "\n".join(rows) + "\n"
        up = self.client.post(
            "/api/dataset/upload",
            data={"file": (io.BytesIO(csv_text.encode("utf-8")), "compass_imu.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(up.status_code, 201)
        mapping = {
            "timestamp": "t_ms",
            "acc_x": "ax",
            "acc_y": "ay",
            "acc_z": "az",
            "gyro_x": "gx",
            "gyro_y": "gy",
            "gyro_z": "gz",
            "gnss_heading": "course",
            "gnss_speed": "speed",
            "gnss_accuracy": "accuracy",
        }
        if include_magnetometer:
            mapping.update({"mag_x": "mx", "mag_y": "my", "mag_z": "mz"})
        cfg = self.client.post(
            "/api/dataset/configure",
            json={
                "source": "uploads",
                "filename": "compass_imu.csv",
                "mapping": mapping,
                "options": {"time_unit": "ms", "speed_unit": "ms", "trip_id": "compass_01"},
            },
        )
        self.assertEqual(cfg.status_code, 200)

    def test_status_and_preprocess_require_active_dataset(self):
        """Before configuring a dataset, status should be unready and preprocess should return 400."""
        status = self.client.get("/api/imu/status")
        self.assertEqual(status.status_code, 200)
        self.assertFalse(status.get_json()["ready"])

        err = self.client.post("/api/imu/preprocess", json={"filter_method": "butterworth"})
        self.assertEqual(err.status_code, 400)

    def test_butterworth_noise_reduction_gyro_bias_and_tilt_alignment(self):
        """Butterworth denoising, gyro bias estimation, and 30-deg tilt alignment should work accurately."""
        self._upload_and_activate_tilted_dataset()

        # Pass cutoff_hz=10.0 on a 10 Hz dataset to also verify Nyquist clamping safety
        resp = self.client.post(
            "/api/imu/preprocess",
            json={
                "filter_method": "butterworth",
                "cutoff_hz": 10.0,
                "filter_order": 4,
                "align_orientation": True,
                "gravity_source": "lpf",
                "remove_gyro_bias": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        meta = payload["meta"]
        series = payload["series"]

        self.assertEqual(meta["sampling_rate_hz"], 10.0)
        self.assertLess(meta["filter_options"]["acc_filter"]["effective_cutoff_hz"], 5.0)
        self.assertGreater(meta["noise_diagnostics"]["acc_vibration_noise_rms"], 0.1)
        self.assertGreater(meta["noise_diagnostics"]["stationary_samples"], 50)

        # Tilt should be detected close to 30 degrees
        self.assertAlmostEqual(meta["orientation_alignment"]["detected_tilt_deg"], 30.0, delta=1.5)

        # Gyro bias should match [0.02, -0.01, 0.015]
        bias = meta["noise_diagnostics"]["gyro_bias_rad_s"]
        self.assertAlmostEqual(bias[0], 0.02, delta=0.002)
        self.assertAlmostEqual(bias[1], -0.01, delta=0.002)
        self.assertAlmostEqual(bias[2], 0.015, delta=0.002)

        # Aligned linear acceleration & unbiased gyro should center near 0
        self.assertLess(abs(float(np.mean(series["acc_aligned"]["x"]))), 0.1)
        self.assertLess(abs(float(np.mean(series["acc_aligned"]["z"]))), 0.1)
        self.assertLess(abs(float(np.mean(series["gyro_aligned"]["z"]))), 0.005)

        # Subsequent GET /api/imu/status should return persisted results
        status = self.client.get("/api/imu/status")
        self.assertEqual(status.status_code, 200)
        self.assertTrue(status.get_json()["ready"])

    def test_alternative_filters_and_invalid_options(self):
        """SavGol and moving_avg should succeed; invalid parameters should fail with HTTP 400."""
        self._upload_and_activate_tilted_dataset()

        for method in ("savgol", "moving_avg", "none"):
            with self.subTest(method=method):
                resp = self.client.post(
                    "/api/imu/preprocess",
                    json={"filter_method": method, "window_size": 7},
                )
                self.assertEqual(resp.status_code, 200)

        # Invalid cutoff
        bad_cutoff = self.client.post(
            "/api/imu/preprocess",
            json={"filter_method": "butterworth", "cutoff_hz": -1.0},
        )
        self.assertEqual(bad_cutoff.status_code, 400)

        # Mapped gravity requested when not mapped
        bad_grav = self.client.post(
            "/api/imu/preprocess",
            json={"gravity_source": "mapped"},
        )
        self.assertEqual(bad_grav.status_code, 400)

    def test_compass_yaw_calibration_aligns_phone_to_driving_course(self):
        self._upload_and_activate_compass_dataset()

        resp = self.client.post(
            "/api/imu/preprocess",
            json={
                "filter_method": "none",
                "yaw_alignment_mode": "compass_to_drive",
                "compass_calibration_duration_sec": 10.0,
            },
        )
        self.assertEqual(resp.status_code, 200)
        alignment = resp.get_json()["meta"]["orientation_alignment"]
        self.assertEqual(alignment["yaw_alignment_mode"], "compass_to_drive")
        self.assertAlmostEqual(alignment["yaw_offset_deg"], 10.0, delta=0.1)
        self.assertEqual(alignment["yaw_calibration"]["sample_count"], 100)
        self.assertTrue(alignment["yaw_calibration"]["calibrated"])

    def test_compass_yaw_calibration_requires_magnetometer_mapping(self):
        self._upload_and_activate_compass_dataset(include_magnetometer=False)

        resp = self.client.post(
            "/api/imu/preprocess",
            json={"yaw_alignment_mode": "compass_to_drive"},
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("magnetometer", resp.get_json()["message"].lower())

    def test_transient_acceleration_is_reported_as_shock_like_vibration(self):
        rows = ["t_ms,ax,ay,az,gx,gy,gz"]
        for i in range(100):
            ax = 6.0 if i == 50 else 0.0
            rows.append(f"{i * 100},{ax},0,9.80665,0,0,0")
        csv_text = "\n".join(rows) + "\n"
        up = self.client.post(
            "/api/dataset/upload",
            data={"file": (io.BytesIO(csv_text.encode("utf-8")), "shock_imu.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(up.status_code, 201)
        cfg = self.client.post(
            "/api/dataset/configure",
            json={
                "source": "uploads",
                "filename": "shock_imu.csv",
                "mapping": {
                    "timestamp": "t_ms",
                    "acc_x": "ax",
                    "acc_y": "ay",
                    "acc_z": "az",
                    "gyro_x": "gx",
                    "gyro_y": "gy",
                    "gyro_z": "gz",
                },
                "options": {"time_unit": "ms", "speed_unit": "ms"},
            },
        )
        self.assertEqual(cfg.status_code, 200)

        resp = self.client.post("/api/imu/preprocess", json={"filter_method": "butterworth"})
        self.assertEqual(resp.status_code, 200)
        meta = resp.get_json()["meta"]
        proc_df = pd.read_csv(Path(self.app.config["PROCESSED_DATA_DIR"]) / "preprocessed_imu.csv")
        self.assertGreater(meta["noise_diagnostics"]["vibration_event_count"], 0)
        self.assertIn("acc_vibration_rms", proc_df.columns)
        self.assertIn("vibration_event", proc_df.columns)

    def test_out_of_order_duplicate_and_invalid_timestamps_normalize_from_zero(self):
        """
        Regression test: an out-of-order row 0 (2503.31 s before a run starting at 0 s),
        duplicates and invalid timestamps. Rows must never be re-sorted (that interleaves
        different parts of a drive); the longest forward-running segment is kept,
        deduplicated, and starts at t=0.0 s.
        """
        rows = ["t_ms,ax,ay,az,gx,gy,gz"]
        # Row 0 intentionally out-of-order (2503.31 s = 2503310 ms)
        rows.append("2503310,0.0,0.0,9.80665,0.0,0.0,0.0")
        # Invalid timestamp row
        rows.append("bad_ts,0.0,0.0,9.80665,0.0,0.0,0.0")
        # Regular 10 Hz rows from 0 ms to 1000 ms + one duplicate at 300 ms
        for ms in [0, 100, 200, 300, 300, 400, 500, 600, 700, 800, 900, 1000]:
            rows.append(f"{ms},0.0,0.0,9.80665,0.0,0.0,0.0")
        csv_text = "\n".join(rows) + "\n"

        up = self.client.post(
            "/api/dataset/upload",
            data={"file": (io.BytesIO(csv_text.encode("utf-8")), "unsorted_ts.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(up.status_code, 201)

        cfg = self.client.post(
            "/api/dataset/configure",
            json={
                "source": "uploads",
                "filename": "unsorted_ts.csv",
                "mapping": {
                    "timestamp": "t_ms",
                    "acc_x": "ax",
                    "acc_y": "ay",
                    "acc_z": "az",
                    "gyro_x": "gx",
                    "gyro_y": "gy",
                    "gyro_z": "gz",
                },
                "options": {"time_unit": "ms", "speed_unit": "ms"},
            },
        )
        self.assertEqual(cfg.status_code, 200)
        timing = cfg.get_json()["active_dataset"]["timing"]
        self.assertGreater(timing["out_of_order_count"], 0)
        self.assertEqual(timing["duplicate_timestamp_count"], 1)
        self.assertEqual(timing["invalid_timestamp_count"], 1)
        self.assertAlmostEqual(timing["duration_seconds"], 1.0, delta=0.01)

        prep = self.client.post("/api/imu/preprocess", json={"filter_method": "none"})
        self.assertEqual(prep.status_code, 200)
        meta = prep.get_json()["meta"]
        ts_diag = meta["timestamp_diagnostics"]
        self.assertEqual(ts_diag["dropped_invalid_timestamps"], 1)
        self.assertEqual(ts_diag["dropped_duplicate_timestamps"], 1)
        self.assertGreater(ts_diag["out_of_order_rows_reordered"], 0)
        self.assertEqual(ts_diag["t_min_sec"], 0.0)
        self.assertTrue(ts_diag["strictly_monotonic"])

        proc_df = pd.read_csv(Path(self.app.config["PROCESSED_DATA_DIR"]) / "preprocessed_imu.csv")
        t_out = proc_df["t_sec"].to_numpy(dtype=float)
        self.assertEqual(t_out[0], 0.0)
        self.assertTrue(np.all(np.diff(t_out) > 0))


if __name__ == "__main__":
    unittest.main()
