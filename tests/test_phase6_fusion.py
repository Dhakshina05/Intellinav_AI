"""
Phase 6 test suite for IntelliNav AI: GNSS & INS Extended Kalman Filter Sensor Fusion.
"""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from intellinav import create_app
from intellinav.dataset_session import DATASET_SESSION_KEY
from intellinav.services.dead_reckoning import enu_to_latlon


class TestPhase6SensorFusion(unittest.TestCase):
    """Tests for 5-state EKF fusion, strict outage masking, covariance growth, and GNSS recovery."""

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

    def _prepare_trip_and_run_dr(
        self,
        include_gnss: bool = True,
        gyro_bias_rad_s: float = 0.0,
        speed_offset_ms: float = 0.0,
        outage_start: float = 3.0,
        outage_end: float = 9.0,
    ):
        """
        Generate a 10 Hz, 15-second trip:
        - t in [0, 5]: straight East at 10 m/s
        - t in (5, 7]: smooth +90 deg turn at 10 m/s
        - t in (7, 15]: straight North at 10 m/s
        Injects optional gyro bias and ML speed offset so Pure DR drifts while EKF recovers.
        """
        dt = 0.1
        t = np.round(np.arange(0.0, 15.01, dt), 2)
        n = len(t)
        true_speed = np.full(n, 10.0)
        true_omega = np.zeros(n)
        turn_mask = (t > 5.0) & (t <= 7.0)
        true_omega[turn_mask] = (math.pi / 2.0) / 2.0

        theta = np.zeros(n)
        east = np.zeros(n)
        north = np.zeros(n)
        for k in range(1, n):
            avg_w = 0.5 * (true_omega[k - 1] + true_omega[k])
            theta[k] = theta[k - 1] + avg_w * dt
            avg_th = 0.5 * (theta[k - 1] + theta[k])
            east[k] = east[k - 1] + true_speed[k] * math.cos(avg_th) * dt
            north[k] = north[k - 1] + true_speed[k] * math.sin(avg_th) * dt

        imu_df = pd.DataFrame(
            {
                "t_sec": t,
                "gyro_aligned_z": true_omega + gyro_bias_rad_s,
                "stationary_flag": np.zeros(n, dtype=int),
            }
        )
        if include_gnss:
            lat, lon = enu_to_latlon(east, north, 52.40, -1.50)
            imu_df["ref_lat"] = lat
            imu_df["ref_lon"] = lon

        pred_df = pd.DataFrame(
            {
                "t_sec": t,
                "pred_speed_ms": np.maximum(0.0, true_speed + speed_offset_ms),
            }
        )

        proc_dir = Path(self.app.config["PROCESSED_DATA_DIR"])
        imu_df.to_csv(proc_dir / "preprocessed_imu.csv", index=False)
        pred_df.to_csv(proc_dir / "predicted_speed.csv", index=False)

        dr_resp = self.client.post(
            "/api/dead-reckoning/run",
            json={
                "outage_start_sec": outage_start,
                "outage_end_sec": outage_end,
                "gyro_yaw_sign": 1,
                "apply_zupt": True,
            },
        )
        self.assertEqual(dr_resp.status_code, 200)

    def test_status_prerequisites_and_parameter_validation(self):
        """Missing DR, missing GNSS coords, and invalid EKF noise parameters must fail cleanly."""
        s0 = self.client.get("/api/fusion/status")
        self.assertEqual(s0.status_code, 200)
        d0 = s0.get_json()
        self.assertFalse(d0["ready"])
        self.assertFalse(d0["dr_ready"])
        self.assertFalse(d0["has_gnss_coordinates"])

        missing_resp = self.client.post("/api/fusion/run", json={})
        self.assertEqual(missing_resp.status_code, 400)

        bad_ct = self.client.post("/api/fusion/run", data="not-json")
        self.assertEqual(bad_ct.status_code, 400)

        # DR without GNSS coordinates
        self._prepare_trip_and_run_dr(include_gnss=False)
        no_gnss = self.client.post("/api/fusion/run", json={})
        self.assertEqual(no_gnss.status_code, 400)

        # DR with GNSS coordinates, then invalid noise params
        self._prepare_trip_and_run_dr(include_gnss=True)
        for bad_payload in (
            {"gnss_noise_std_m": 0},
            {"speed_noise_std_ms": -0.5},
            {"gyro_noise_std_rad_s": "invalid"},
            {"process_pos_noise_m": float("nan")},
        ):
            with self.subTest(payload=bad_payload):
                resp = self.client.post("/api/fusion/run", json=bad_payload)
                self.assertEqual(resp.status_code, 400)

    def test_strict_zero_gnss_leakage_inside_outage_window(self):
        """
        EKF states and innovations must be bit-for-bit identical even when all
        reference GNSS coordinates inside the outage window are erased (NaN).
        """
        self._prepare_trip_and_run_dr(include_gnss=True, gyro_bias_rad_s=0.02, speed_offset_ms=0.4)

        resp1 = self.client.post("/api/fusion/run", json={})
        self.assertEqual(resp1.status_code, 200)
        proc_dir = Path(self.app.config["PROCESSED_DATA_DIR"])
        df1 = pd.read_csv(proc_dir / "ekf_fusion.csv")

        # Confirm GNSS innovations are strictly skipped inside outage
        outage_rows = df1["gnss_available"] == 0
        self.assertTrue(outage_rows.any())
        self.assertTrue(df1.loc[outage_rows, "ekf_innovation_m"].isna().all())
        self.assertTrue(df1.loc[~outage_rows, "ekf_innovation_m"].notna().all())

        # Erase ref_lat / ref_lon inside outage window in dead_reckoning.csv and re-run EKF
        dr_csv_path = proc_dir / "dead_reckoning.csv"
        dr_df = pd.read_csv(dr_csv_path)
        dr_df.loc[dr_df["gnss_available"] == 0, ["ref_lat", "ref_lon"]] = np.nan
        dr_df.to_csv(dr_csv_path, index=False)

        resp2 = self.client.post("/api/fusion/run", json={})
        self.assertEqual(resp2.status_code, 200)
        df2 = pd.read_csv(proc_dir / "ekf_fusion.csv")

        for col in ("ekf_east_m", "ekf_north_m", "ekf_heading_rad", "ekf_speed_ms", "ekf_pos_std_m"):
            np.testing.assert_allclose(df1[col], df2[col], atol=1e-9)

    def test_outage_uncertainty_growth_gnss_recovery_and_dashboard(self):
        """
        During an outage with gyro bias + speed error, uncertainty 1-sigma grows,
        and upon GNSS recovery EKF collapses error far below unassisted Pure DR.
        """
        true_bias = 0.03
        self._prepare_trip_and_run_dr(
            include_gnss=True,
            gyro_bias_rad_s=true_bias,
            speed_offset_ms=0.8,
            outage_start=3.0,
            outage_end=9.0,
        )

        resp = self.client.post(
            "/api/fusion/run",
            json={
                "gnss_noise_std_m": 2.5,
                "speed_noise_std_ms": 0.8,
                "gyro_noise_std_rad_s": 0.03,
                "process_pos_noise_m": 0.25,
                "gyro_bias_rw_std": 0.005,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "fused")
        self.assertTrue(data["ready"])

        meta = data["meta"]
        series = data["series"]

        # 1. Uncertainty must grow during outage and collapse after GNSS recovery
        pre_std = [std for std, g in zip(series["ekf_pos_std_m"], series["gnss_available"]) if g == 1]
        out_std = [std for std, g in zip(series["ekf_pos_std_m"], series["gnss_available"]) if g == 0]
        self.assertGreater(max(out_std), max(pre_std))
        self.assertGreater(meta["peak_uncertainty_std_m"], meta["recovery_final_uncertainty_std_m"])

        # 2. EKF must recover smoothly post-outage while Pure DR keeps drifting
        post_ekf_rmse = meta["metrics"]["post_recovery"]["ekf"]["rmse_m"]
        post_dr_rmse = meta["metrics"]["post_recovery"]["dead_reckoning"]["rmse_m"]
        self.assertIsNotNone(post_ekf_rmse)
        self.assertIsNotNone(post_dr_rmse)
        self.assertLess(post_ekf_rmse, post_dr_rmse * 0.35)

        # 3. Gyro bias estimate should move in the direction of the injected positive bias
        self.assertGreater(meta["final_estimated_gyro_bias_rad_s"], 0.005)

        # 4. Status endpoint & dashboard/fusion pages reflect Phase 6 results
        status_resp = self.client.get("/api/fusion/status")
        self.assertEqual(status_resp.status_code, 200)
        self.assertTrue(status_resp.get_json()["ready"])

        fusion_page = self.client.get("/sensor-fusion")
        self.assertEqual(fusion_page.status_code, 200)

        dash_page = self.client.get("/dashboard")
        self.assertEqual(dash_page.status_code, 200)
        self.assertIn(b"EKF GNSS/INS Fusion", dash_page.data)
        self.assertIn(b"Outage + Recovery", dash_page.data)

    def test_ai_speed_dispersion_inflates_measurement_noise_and_reports_nhc_assumption(self):
        self._prepare_trip_and_run_dr(include_gnss=True)
        proc_dir = Path(self.app.config["PROCESSED_DATA_DIR"])
        pred_path = proc_dir / "predicted_speed.csv"
        pred_df = pd.read_csv(pred_path)
        model_spread = np.linspace(0.1, 1.0, len(pred_df))
        pred_df["pred_speed_std_ms"] = model_spread
        pred_df.to_csv(pred_path, index=False)

        resp = self.client.post("/api/fusion/run", json={"speed_noise_std_ms": 0.8})
        self.assertEqual(resp.status_code, 200)
        meta = resp.get_json()["meta"]
        fused_df = pd.read_csv(proc_dir / "ekf_fusion.csv")

        self.assertTrue(meta["parameters"]["ai_speed_uncertainty_used"])
        self.assertEqual(meta["motion_model"]["nonholonomic_lateral_velocity_m_s"], 0.0)
        self.assertFalse(meta["motion_model"]["independent_lateral_velocity_measurement"])
        expected_std = np.sqrt(0.8**2 + model_spread**2)
        np.testing.assert_allclose(
            fused_df["ekf_speed_noise_std_ms"].to_numpy(dtype=float),
            expected_std,
            atol=1e-4,
        )

    def test_shock_event_rejects_speed_measurement_for_that_sample(self):
        self._prepare_trip_and_run_dr(include_gnss=True)
        proc_dir = Path(self.app.config["PROCESSED_DATA_DIR"])
        imu_path = proc_dir / "preprocessed_imu.csv"
        imu_df = pd.read_csv(imu_path)
        imu_df["vibration_event"] = 0
        imu_df.loc[50, "vibration_event"] = 1
        imu_df.to_csv(imu_path, index=False)

        resp = self.client.post("/api/fusion/run", json={})
        self.assertEqual(resp.status_code, 200)
        meta = resp.get_json()["meta"]
        fused_df = pd.read_csv(proc_dir / "ekf_fusion.csv")

        self.assertEqual(meta["parameters"]["shock_event_speed_updates_rejected"], 1)
        self.assertTrue(meta["parameters"]["shock_event_rejection_enabled"])
        self.assertTrue(np.isnan(fused_df.loc[50, "ekf_speed_noise_std_ms"]))
        self.assertTrue(np.isfinite(fused_df.loc[49, "ekf_speed_noise_std_ms"]))


if __name__ == "__main__":
    unittest.main()
