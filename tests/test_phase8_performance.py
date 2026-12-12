"""
Phase 8 test suite for IntelliNav AI: Ground-Truth Performance Analysis & Benchmarking.
"""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from intellinav import create_app
from intellinav.dataset_session import DATASET_SESSION_KEY
from intellinav.services.dead_reckoning import enu_to_latlon


class TestPhase8PerformanceAnalysis(unittest.TestCase):
    """Tests for unified ground-truth benchmarking, outage sweep isolation, and CSV/JSON export."""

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

    def _setup_full_pipeline(self):
        """
        Populate a 25s, 10Hz trip across Phases 3-7 (with mocked Overpass for Phase 7)
        and a realistic Phase 4 speed_model_meta.json.
        """
        dt = 0.1
        t = np.round(np.arange(0.0, 25.01, dt), 2)
        n = len(t)
        true_speed = np.full(n, 10.0)
        omega_z = np.zeros(n)

        # Straight East road: east = 10 * t, north = 0
        east_true = 10.0 * t
        north_true = np.zeros(n)
        lat, lon = enu_to_latlon(east_true, north_true, 52.40, -1.50)

        imu_df = pd.DataFrame(
            {
                "t_sec": t,
                "gyro_aligned_z": omega_z + 0.02,  # small gyro bias so DR drifts laterally
                "stationary_flag": np.zeros(n, dtype=int),
                "ref_lat": lat,
                "ref_lon": lon,
            }
        )
        pred_df = pd.DataFrame(
            {
                "t_sec": t,
                "pred_speed_ms": true_speed + 0.5,
            }
        )

        proc_dir = Path(self.app.config["PROCESSED_DATA_DIR"])
        models_dir = Path(self.app.config["MODELS_DIR"])
        imu_df.to_csv(proc_dir / "preprocessed_imu.csv", index=False)
        pred_df.to_csv(proc_dir / "predicted_speed.csv", index=False)

        (models_dir / "speed_model_meta.json").write_text(
            json.dumps(
                {
                    "model_type": "random_forest",
                    "model_label": "Random Forest Regressor",
                    "train_trips": ["trip_train_1"],
                    "test_trips": ["trip_test_2"],
                    "test_metrics": {
                        "rmse_ms": 0.42,
                        "mae_ms": 0.31,
                        "max_error_ms": 1.15,
                        "r2_score": 0.94,
                        "rmse_kmh": 1.512,
                        "mae_kmh": 1.116,
                    },
                }
            ),
            encoding="utf-8",
        )

        # Phase 5: Outage [5.0, 12.0] s
        dr_resp = self.client.post(
            "/api/dead-reckoning/run",
            json={"outage_start_sec": 5.0, "outage_end_sec": 12.0, "gyro_yaw_sign": 1},
        )
        self.assertEqual(dr_resp.status_code, 200)

        # Phase 6: EKF Fusion
        ekf_resp = self.client.post("/api/fusion/run", json={})
        self.assertEqual(ekf_resp.status_code, 200)

        # Phase 7: OSM Map Matching (mock Overpass straight East road)
        road_lat, road_lon = enu_to_latlon(np.array([0.0, 300.0]), np.array([0.0, 0.0]), 52.40, -1.50)
        mock_payload = {
            "elements": [
                {
                    "type": "way",
                    "id": 5001,
                    "tags": {"name": "A45 Trunk Road", "highway": "primary"},
                    "geometry": [
                        {"lat": float(road_lat[0]), "lon": float(road_lon[0])},
                        {"lat": float(road_lat[1]), "lon": float(road_lon[1])},
                    ],
                }
            ]
        }
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = json.dumps(mock_payload)
        mock_resp.json.return_value = mock_payload
        with patch("intellinav.services.map_matching.requests.post", return_value=mock_resp):
            mm_resp = self.client.post("/api/map-matching/run", json={"source_trajectory": "ekf"})
            self.assertEqual(mm_resp.status_code, 200)

    def test_prerequisites_export_guard_and_validation(self):
        """Empty pipeline cannot evaluate or export; invalid options return HTTP 400."""
        s0 = self.client.get("/api/performance/status")
        self.assertEqual(s0.status_code, 200)
        d0 = s0.get_json()
        self.assertFalse(d0["ready"])
        self.assertFalse(d0["can_evaluate"])

        self.assertEqual(self.client.post("/api/performance/evaluate", json={}).status_code, 400)
        self.assertEqual(self.client.post("/api/performance/evaluate", data="bad").status_code, 400)
        self.assertEqual(self.client.get("/api/performance/export").status_code, 404)

        self._setup_full_pipeline()
        for bad_payload in (
            {"durations_sec": []},
            {"durations_sec": ["abc"]},
            {"run_outage_sweep": True, "durations_sec": [-3.0]},
        ):
            with self.subTest(payload=bad_payload):
                resp = self.client.post("/api/performance/evaluate", json=bad_payload)
                self.assertEqual(resp.status_code, 400)

    def test_ground_truth_report_outage_sweep_isolation_and_exports(self):
        """
        Generates full report across Phases 4-7, runs isolated outage duration sweep,
        preserves saved Phase 5/6 outage metadata, and exports JSON & CSV cleanly.
        """
        self._setup_full_pipeline()

        eval_resp = self.client.post(
            "/api/performance/evaluate",
            json={"run_outage_sweep": True, "durations_sec": [5, 10, 15, 60]},
        )
        self.assertEqual(eval_resp.status_code, 200)
        payload = eval_resp.get_json()
        self.assertEqual(payload["status"], "evaluated")
        self.assertTrue(payload["ready"])

        report = payload["report"]
        self.assertTrue(report["scientific_transparency"]["no_fabricated_metrics"])
        self.assertEqual(report["speed_model"]["test_metrics"]["rmse_ms"], 0.42)

        # Verify EKF improved over unassisted Pure DR on full trip & post-recovery
        imp = report["improvements"]
        self.assertGreater(imp["ekf_vs_dr_full_rmse_reduction_pct"], 0.0)
        self.assertGreater(imp["ekf_vs_dr_recovery_rmse_reduction_pct"], 0.0)

        # Verify outage duration sweep: 5s, 10s, 15s measured; 60s honestly skipped
        sweep = report["outage_sweep"]
        self.assertEqual(len(sweep), 4)
        self.assertEqual([r["status"] for r in sweep], ["measured", "measured", "measured", "skipped"])
        self.assertGreater(sweep[2]["dr_outage_end_error_m"], sweep[0]["dr_outage_end_error_m"])

        # Verify isolated sweep did NOT overwrite the user's saved [5.0, 12.0] s Phase 5/6 outputs
        proc_dir = Path(self.app.config["PROCESSED_DATA_DIR"])
        dr_meta_after = json.loads((proc_dir / "dead_reckoning_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(dr_meta_after["outage_start_sec"], 5.0)
        self.assertEqual(dr_meta_after["outage_end_sec"], 12.0)

        # Verify JSON & CSV exports and format validation
        json_exp = self.client.get("/api/performance/export?format=json")
        self.assertEqual(json_exp.status_code, 200)
        self.assertIn("trajectory_segments", json_exp.get_json())

        csv_exp = self.client.get("/api/performance/export?format=csv")
        self.assertEqual(csv_exp.status_code, 200)
        csv_text = csv_exp.data.decode("utf-8")
        self.assertIn("trajectory_benchmark_m", csv_text)
        self.assertIn("outage_duration_sweep", csv_text)

        bad_exp = self.client.get("/api/performance/export?format=xml")
        self.assertEqual(bad_exp.status_code, 400)

        # Verify health phase == 8 and /performance page returns 200
        health = self.client.get("/api/health").get_json()
        self.assertEqual(health["phase"], 8)
        self.assertEqual(self.client.get("/performance").status_code, 200)


if __name__ == "__main__":
    unittest.main()
