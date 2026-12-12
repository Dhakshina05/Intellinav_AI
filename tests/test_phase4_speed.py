"""
Phase 4 test suite for IntelliNav AI: AI Speed Prediction, Trip Splitting & Joblib.
"""

import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from intellinav import create_app
from intellinav.dataset_session import DATASET_SESSION_KEY
from intellinav.services.speed_model import extract_imu_window_features


def _make_drive_csv(n_samples: int = 100, fs: float = 10.0, seed: int = 0) -> str:
    """
    Generate a synthetic 10 Hz smartphone IMU + reference speed trip where
    dynamic horizontal acceleration variance correlates physically with vehicle speed.
    """
    rng = np.random.default_rng(seed)
    lines = ["t_ms,ax,ay,az,gx,gy,gz,ref_speed_ms"]
    for i in range(n_samples):
        t_ms = int(round(i * (1000.0 / fs)))
        t_s = t_ms / 1000.0
        # Smooth speed profile between 0 and 12 m/s
        speed = 6.0 * (1.0 - math.cos(2.0 * math.pi * t_s / (n_samples / fs)))
        # Road vibration & acceleration amplitude increases with speed
        amp = 0.05 + 0.08 * speed
        ax = amp * math.sin(2.5 * t_s) + float(rng.normal(0.0, 0.03 * speed + 0.01))
        ay = amp * math.cos(1.8 * t_s) + float(rng.normal(0.0, 0.02 * speed + 0.01))
        az = 9.80665 + float(rng.normal(0.0, 0.02))
        gx = float(rng.normal(0.0, 0.005))
        gy = float(rng.normal(0.0, 0.005))
        gz = 0.02 * math.sin(0.5 * t_s)
        lines.append(f"{t_ms},{ax:.5f},{ay:.5f},{az:.5f},{gx:.5f},{gy:.5f},{gz:.5f},{speed:.4f}")
    return "\n".join(lines) + "\n"


class TestPhase4SpeedPrediction(unittest.TestCase):
    """Tests for causal IMU-only features, trip-level splitting, and Joblib persistence."""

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

    def _upload_and_configure_trip(self, filename: str, trip_id: str, seed: int) -> str:
        csv_text = _make_drive_csv(n_samples=100, fs=10.0, seed=seed)
        up = self.client.post(
            "/api/dataset/upload",
            data={"file": (io.BytesIO(csv_text.encode("utf-8")), filename)},
            content_type="multipart/form-data",
        )
        self.assertEqual(up.status_code, 201)

        cfg = self.client.post(
            "/api/dataset/configure",
            json={
                "source": "uploads",
                "filename": filename,
                "mapping": {
                    "timestamp": "t_ms",
                    "acc_x": "ax",
                    "acc_y": "ay",
                    "acc_z": "az",
                    "gyro_x": "gx",
                    "gyro_y": "gy",
                    "gyro_z": "gz",
                    "gnss_speed": "ref_speed_ms",
                },
                "options": {"time_unit": "ms", "speed_unit": "ms", "trip_id": trip_id},
            },
        )
        self.assertEqual(cfg.status_code, 200)
        return f"uploads::{filename}::{trip_id}"

    def test_feature_extractor_excludes_gnss_and_reference_fields(self):
        """Feature matrix must strictly contain IMU-only columns (never GNSS or ref_*)."""
        df = pd.DataFrame(
            {
                "t_sec": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
                "acc_aligned_x": [0.1, 0.2, 0.1, 0.0, -0.1, 0.2],
                "acc_aligned_y": [0.0, 0.1, -0.1, 0.2, 0.1, 0.0],
                "acc_aligned_z": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "gyro_aligned_x": [0.01] * 6,
                "gyro_aligned_y": [0.0] * 6,
                "gyro_aligned_z": [0.02] * 6,
                "acc_vibration_rms": [0.0, 0.1, 0.2, 0.3, 0.2, 0.1],
                "vibration_event": [0, 0, 1, 0, 0, 0],
                "stationary_flag": [0] * 6,
                "ref_speed_ms": [9999.0] * 6,
                "ref_lat": [52.4] * 6,
                "ref_lon": [-1.5] * 6,
            }
        )
        feat_df, names = extract_imu_window_features(df, sampling_rate_hz=10.0, window_sec=1.0)
        for col in names:
            self.assertFalse(col.startswith("ref_"))
            self.assertNotIn("gnss", col.lower())
            self.assertNotIn("gps", col.lower())
        self.assertIn("vibration_rms_mean_short", names)
        self.assertIn("vibration_event_ratio_short", names)
        self.assertFalse((feat_df > 1000).any().any())

    def test_trip_split_enforces_no_leakage_and_min_two_trips(self):
        """Training must fail cleanly if <2 trips exist or if train/test trips overlap."""
        key1 = self._upload_and_configure_trip("trip_a.csv", "trip_a", seed=1)

        # Single-trip training rejected
        single_resp = self.client.post(
            "/api/speed/train",
            json={"train_trips": [key1], "test_trips": [key1], "model_type": "random_forest"},
        )
        self.assertEqual(single_resp.status_code, 400)

        key2 = self._upload_and_configure_trip("trip_b.csv", "trip_b", seed=2)
        # Overlapping split rejected
        overlap_resp = self.client.post(
            "/api/speed/train",
            json={"train_trips": [key1, key2], "test_trips": [key2], "model_type": "random_forest"},
        )
        self.assertEqual(overlap_resp.status_code, 400)
        self.assertIn("leakage", overlap_resp.get_json()["message"].lower())

    def test_train_save_joblib_and_predict_active_trip(self):
        """Multi-trip training should persist Joblib model, evaluate held-out test trip, and predict active trip."""
        train_key = self._upload_and_configure_trip("drive_train.csv", "drive_train", seed=10)
        test_key = self._upload_and_configure_trip("drive_test.csv", "drive_test", seed=20)

        # Invalid model type rejected
        bad_model = self.client.post(
            "/api/speed/train",
            json={"train_trips": [train_key], "test_trips": [test_key], "model_type": "invalid_algo"},
        )
        self.assertEqual(bad_model.status_code, 400)

        # Train Random Forest on drive_train and evaluate on drive_test
        train_resp = self.client.post(
            "/api/speed/train",
            json={
                "train_trips": [train_key],
                "test_trips": [test_key],
                "model_type": "random_forest",
                "window_sec": 1.5,
            },
        )
        self.assertEqual(train_resp.status_code, 200)
        payload = train_resp.get_json()
        self.assertTrue(payload["model_ready"])
        self.assertEqual(payload["model_meta"]["train_trips"], ["drive_train"])
        self.assertEqual(payload["model_meta"]["test_trips"], ["drive_test"])
        self.assertGreaterEqual(payload["model_meta"]["test_metrics"]["rmse_ms"], 0.0)
        self.assertTrue((Path(self.app.config["MODELS_DIR"]) / "speed_model.joblib").is_file())

        # Preprocess active trip (drive_test) in Phase 3 and run Phase 4 inference
        prep_resp = self.client.post("/api/imu/preprocess", json={"filter_method": "butterworth"})
        self.assertEqual(prep_resp.status_code, 200)

        legacy_meta_path = Path(self.app.config["PROCESSED_DATA_DIR"]) / "preprocessed_imu_meta.json"
        legacy_meta = json.loads(legacy_meta_path.read_text(encoding="utf-8"))
        legacy_meta.pop("processing_options", None)
        legacy_meta_path.write_text(json.dumps(legacy_meta), encoding="utf-8")

        pred_resp = self.client.post("/api/speed/predict")
        self.assertEqual(pred_resp.status_code, 200)
        pred_data = pred_resp.get_json()
        self.assertIsNotNone(pred_data["active_prediction_meta"])
        self.assertFalse(pred_data["active_prediction_meta"]["trained_on_this_trip"])
        self.assertTrue((Path(self.app.config["PROCESSED_DATA_DIR"]) / "predicted_speed.csv").is_file())
        predictions = pd.read_csv(
            Path(self.app.config["PROCESSED_DATA_DIR"]) / "predicted_speed.csv"
        )
        self.assertIn("pred_speed_std_ms", predictions.columns)
        self.assertTrue(np.isfinite(predictions["pred_speed_std_ms"]).all())
        self.assertGreaterEqual(predictions["pred_speed_std_ms"].min(), 0.0)

        # Also verify Ridge baseline model works cleanly
        ridge_resp = self.client.post(
            "/api/speed/train",
            json={"train_trips": [train_key], "test_trips": [test_key], "model_type": "ridge"},
        )
        self.assertEqual(ridge_resp.status_code, 200)


if __name__ == "__main__":
    unittest.main()
