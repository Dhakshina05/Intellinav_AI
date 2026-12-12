"""
Phase 5 test suite for IntelliNav AI: Inertial Dead Reckoning & Outage Propagation.
"""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from intellinav import create_app
from intellinav.dataset_session import DATASET_SESSION_KEY
from intellinav.services.dead_reckoning import enu_to_latlon, latlon_to_enu


class TestPhase5DeadReckoning(unittest.TestCase):
    """Tests for ENU geodesy, outage propagation, anti-leakage, and error metrics."""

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

    def _write_kinematic_trip(self, include_gnss: bool = True, mask_outage_ref: bool = False):
        """
        Create a deterministic 10 Hz, 10-second kinematic trip:
        - t in [0, 4]: moving East at 10 m/s
        - t in (4, 5]: turning +90 deg (pi/2 rad/s for 1s) at 10 m/s
        - t in (5, 10]: moving North at 10 m/s
        """
        dt = 0.1
        t = np.round(np.arange(0.0, 10.01, dt), 2)
        n = len(t)
        speed = np.full(n, 10.0)
        omega_z = np.zeros(n)
        # Turn smoothly between indices 40 and 50 (1.0 s duration -> pi/2 rad)
        omega_z[41:51] = math.pi / 2.0

        theta = np.zeros(n)
        east = np.zeros(n)
        north = np.zeros(n)
        for k in range(1, n):
            avg_w = 0.5 * (omega_z[k - 1] + omega_z[k])
            theta[k] = theta[k - 1] + avg_w * dt
            avg_th = 0.5 * (theta[k - 1] + theta[k])
            east[k] = east[k - 1] + speed[k] * math.cos(avg_th) * dt
            north[k] = north[k - 1] + speed[k] * math.sin(avg_th) * dt

        imu_df = pd.DataFrame(
            {
                "t_sec": t,
                "gyro_aligned_z": omega_z,
                "stationary_flag": np.zeros(n, dtype=int),
            }
        )
        if include_gnss:
            lat, lon = enu_to_latlon(east, north, 52.40, -1.50)
            if mask_outage_ref:
                # Mask strictly AFTER outage start (t > 2.0 and t <= 8.0) so last fix at t=2.0 is known
                outage_idx = (t > 2.0) & (t <= 8.0)
                lat[outage_idx] = np.nan
                lon[outage_idx] = np.nan
            imu_df["ref_lat"] = lat
            imu_df["ref_lon"] = lon

        pred_df = pd.DataFrame({"t_sec": t, "pred_speed_ms": speed})
        proc_dir = Path(self.app.config["PROCESSED_DATA_DIR"])
        imu_df.to_csv(proc_dir / "preprocessed_imu.csv", index=False)
        pred_df.to_csv(proc_dir / "predicted_speed.csv", index=False)

    def test_latlon_enu_roundtrip(self):
        """Local tangent plane projection should round-trip accurately."""
        e_in = np.array([0.0, 120.5, -45.2])
        n_in = np.array([0.0, 85.3, 210.7])
        lat, lon = enu_to_latlon(e_in, n_in, 52.40166, -1.50529)
        e_out, n_out = latlon_to_enu(lat, lon, 52.40166, -1.50529)
        np.testing.assert_allclose(e_out, e_in, atol=1e-4)
        np.testing.assert_allclose(n_out, n_in, atol=1e-4)

    def test_requires_prerequisites_and_validates_outage_bounds(self):
        """Missing prerequisites and invalid outage windows should return HTTP 400."""
        missing_resp = self.client.post("/api/dead-reckoning/run", json={})
        self.assertEqual(missing_resp.status_code, 400)

        self._write_kinematic_trip(include_gnss=True)
        bad_window = self.client.post(
            "/api/dead-reckoning/run",
            json={"outage_start_sec": 8.0, "outage_end_sec": 3.0},
        )
        self.assertEqual(bad_window.status_code, 400)

        out_of_bounds = self.client.post(
            "/api/dead-reckoning/run",
            json={"outage_start_sec": 1.0, "outage_end_sec": 50.0},
        )
        self.assertEqual(out_of_bounds.status_code, 400)

    def test_outage_propagation_and_strict_zero_gnss_leakage(self):
        """
        Propagated DR coordinates during [2.0, 8.0] s must match ground truth and
        must be identical even when reference GNSS inside the outage is NaN.
        """
        self._write_kinematic_trip(include_gnss=True, mask_outage_ref=False)
        resp1 = self.client.post(
            "/api/dead-reckoning/run",
            json={"outage_start_sec": 2.0, "outage_end_sec": 8.0, "gyro_yaw_sign": 1},
        )
        self.assertEqual(resp1.status_code, 200)
        d1 = resp1.get_json()
        self.assertTrue(d1["ready"])
        self.assertAlmostEqual(d1["meta"]["outage_metrics"]["outage_ate_rmse_m"], 0.0, delta=0.1)
        dr_csv_1 = pd.read_csv(Path(self.app.config["PROCESSED_DATA_DIR"]) / "dead_reckoning.csv")

        # Now erase all reference GNSS lat/lon inside [2.0, 8.0] and re-run
        self._write_kinematic_trip(include_gnss=True, mask_outage_ref=True)
        resp2 = self.client.post(
            "/api/dead-reckoning/run",
            json={"outage_start_sec": 2.0, "outage_end_sec": 8.0, "gyro_yaw_sign": 1},
        )
        self.assertEqual(resp2.status_code, 200)
        dr_csv_2 = pd.read_csv(Path(self.app.config["PROCESSED_DATA_DIR"]) / "dead_reckoning.csv")

        np.testing.assert_allclose(dr_csv_1["dr_east_m"], dr_csv_2["dr_east_m"], atol=1e-6)
        np.testing.assert_allclose(dr_csv_1["dr_north_m"], dr_csv_2["dr_north_m"], atol=1e-6)

    def test_relative_dead_reckoning_without_gnss_coords(self):
        """IMU-only datasets without lat/lon should run relative dead reckoning cleanly."""
        self._write_kinematic_trip(include_gnss=False)
        resp = self.client.post(
            "/api/dead-reckoning/run",
            json={"outage_start_sec": 1.0, "outage_end_sec": 8.0, "initial_heading_deg": 90.0},
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertFalse(payload["meta"]["has_reference_coordinates"])
        self.assertIsNone(payload["meta"]["outage_metrics"])
        self.assertGreater(payload["meta"]["dr_outage_distance_m"], 60.0)

    def test_timestamp_alignment_stale_negative_bounds_and_min_outage_samples(self):
        """
        Phase 5 must align IMU and predicted speed by timestamp, reject stale negative/unsorted
        timestamps, and fail clearly when the outage window holds fewer than 2 samples.
        """
        self._write_kinematic_trip(include_gnss=False)
        proc_dir = Path(self.app.config["PROCESSED_DATA_DIR"])

        # 1. Window between 10 Hz samples (0.01..0.05 s) contains 0 samples -> clear HTTP 400
        too_narrow = self.client.post(
            "/api/dead-reckoning/run",
            json={"outage_start_sec": 0.01, "outage_end_sec": 0.05},
        )
        self.assertEqual(too_narrow.status_code, 400)
        self.assertIn("valid IMU/speed sample", too_narrow.get_json()["message"])

        # 2. Reordered predicted_speed.csv with matching timestamps should still align cleanly
        pred_df = pd.read_csv(proc_dir / "predicted_speed.csv")
        pred_df.sample(frac=1.0, random_state=42).to_csv(proc_dir / "predicted_speed.csv", index=False)
        aligned_resp = self.client.post(
            "/api/dead-reckoning/run",
            json={"outage_start_sec": 2.0, "outage_end_sec": 8.0},
        )
        self.assertEqual(aligned_resp.status_code, 200)

        # 3. Incompatible predicted_speed timestamps must return HTTP 400
        bad_pred = pred_df.copy()
        bad_pred["t_sec"] = bad_pred["t_sec"] + 500.0
        bad_pred.to_csv(proc_dir / "predicted_speed.csv", index=False)
        mismatch_resp = self.client.post(
            "/api/dead-reckoning/run",
            json={"outage_start_sec": 2.0, "outage_end_sec": 8.0},
        )
        self.assertEqual(mismatch_resp.status_code, 400)
        self.assertIn("Timestamp mismatch", mismatch_resp.get_json()["message"])

        # 4. Negative timestamps in preprocessed_imu.csv must be flagged & rejected
        imu_df = pd.read_csv(proc_dir / "preprocessed_imu.csv")
        imu_df["t_sec"] = imu_df["t_sec"] - 2503.31
        imu_df.to_csv(proc_dir / "preprocessed_imu.csv", index=False)
        status_resp = self.client.get("/api/dead-reckoning/status").get_json()
        self.assertFalse(status_resp["trip_bounds"]["timestamps_valid"])
        neg_resp = self.client.post(
            "/api/dead-reckoning/run",
            json={"outage_start_sec": -10.0, "outage_end_sec": -2.0},
        )
        self.assertEqual(neg_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
