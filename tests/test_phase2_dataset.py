"""
Phase 2 test suite for IntelliNav AI: Configurable Dataset Loader & Upload API.

Uses isolated temporary storage directories so automated tests never modify
the user's real data/raw, data/uploads, or data/processed folders.
"""

import io
import json
from pathlib import Path
import tempfile
import unittest

from intellinav import create_app


IOVNBD_SAMPLE_CSV = (
    "GPS LATITUDE (degrees), GPS LONGITUDE (degrees), GPS ALTITUDE (m), "
    "GPS SPEED (Kmh), GPS ACCURACY (m), GPS ORIENTATION (°),GPS SATELLITES IN RANGE, "
    "TIME SINCE START (ms), DATE (YYYY-MO-DD HH-MI-SS_SSS), "
    "ACCELEROMETER X (m/s²) , ACCELEROMETER Y (m/s²), ACCELEROMETER Z (m/s²), "
    "GRAVITY X (m/s²), GRAVITY Y (m/s²), GRAVITY Z (m/s²), "
    "GYROSCOPE X (rad/s), GYROSCOPE Y (rad/s), GYROSCOPE Z (rad/s), "
    "MAGNETIC FIELD X (μT), MAGNETIC FIELD Y (μT), MAGNETIC FIELD Z (μT), "
    "ORIENTATION (Azimuth) (°), ORIENTATION (Pitch) (°), ORIENTATION (Roll ) (°)\n"
    "52.40166,-1.50529,147.5,5.57,3,241.65,27 / 28,2922,2019-09-08 10:07:49:546,"
    "0.1002,1.539,9.8338,0.0028,0.0048,9.8066,0.0187,-0.0607,-0.0069,-12.1,18.7,-41.3,18.78,-78.2,-153.5\n"
    "52.40166,-1.50529,147.5,5.57,3,241.65,27 / 28,3022,2019-09-08 10:07:49:646,"
    "0.3661,-0.5675,10.2633,0.0112,-0.0054,9.8066,-0.0116,-0.0595,-0.0168,-11.8,18.5,-41.4,18.42,-78.22,-153.78\n"
    "52.40166,-1.50529,147.5,6.12,3,241.65,27 / 28,3122,2019-09-08 10:07:49:746,"
    "0.0257,0.7192,9.7339,0.0061,-0.0161,9.8065,-0.0143,-0.0524,0.0234,-11.9,18.6,-41.2,17.81,-78.15,-154.56\n"
)

IOVNBD_CATEGORISED_CSV = (
    "GPS LATITUDE (degrees), GPS LONGITUDE (degrees), GPS SPEED (Kmh), "
    "TIME SINCE START (ms), ACCELEROMETER X (m/s²) , ACCELEROMETER Y (m/s²), "
    "ACCELEROMETER Z (m/s²), GYROSCOPE Yaw (rad/s), GYROSCOPE Pitch (rad/s), "
    "GYROSCOPE Roll (rad/s)\n"
    "52.40,-1.50,10.0,1000,0.1,0.2,9.8,0.01,0.02,0.03\n"
    "52.40,-1.50,10.5,1100,0.2,0.1,9.8,0.02,0.01,0.00\n"
)

CUSTOM_USER_CSV = (
    "t_sec,ax,ay,az,gx,gy,gz,ref_v\n"
    "0.0,0.1,0.0,9.81,0.001,0.002,-0.001,3.5\n"
    "0.1,0.2,0.1,9.80,0.002,0.001,0.000,3.6\n"
    "0.2,0.15,0.05,9.82,0.000,-0.001,0.002,3.7\n"
)


class TestPhase2DatasetLoader(unittest.TestCase):
    """Tests for IO-VNBD schema inspection, file upload, and configurable mapping."""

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

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_upload_and_inspect_iovnbd_uncategorised_csv(self):
        """Uploading an IO-VNBD X/Y/Z CSV should detect its actual columns and preset."""
        resp = self.client.post(
            "/api/dataset/upload",
            data={"file": (io.BytesIO(IOVNBD_SAMPLE_CSV.encode("utf-8")), "S-S1.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 201)
        payload = resp.get_json()
        insp = payload["inspection"]
        self.assertEqual(insp["row_count"], 3)
        self.assertEqual(insp["detected_preset_id"], "iovnbd_smartphone_xyz")
        self.assertEqual(insp["suggested_mapping"]["acc_x"], "ACCELEROMETER X (m/s²)")
        self.assertEqual(insp["suggested_mapping"]["gyro_x"], "GYROSCOPE X (rad/s)")
        self.assertEqual(insp["suggested_mapping"]["mag_x"], "MAGNETIC FIELD X (μT)")
        self.assertEqual(insp["suggested_units"]["speed_unit"], "ms")  # IO-VNBD phone speed is m/s despite its header

    def test_inspect_iovnbd_categorised_yaw_pitch_roll(self):
        """Categorised IO-VNBD files using Gyroscope Yaw/Pitch/Roll should be detected cleanly."""
        raw_file = Path(self.app.config["RAW_DATA_DIR"]) / "S-S1_cat.csv"
        raw_file.write_text(IOVNBD_CATEGORISED_CSV, encoding="utf-8")

        resp = self.client.post(
            "/api/dataset/inspect",
            json={"source": "raw", "filename": "S-S1_cat.csv"},
        )
        self.assertEqual(resp.status_code, 200)
        insp = resp.get_json()["inspection"]
        self.assertEqual(insp["detected_preset_id"], "iovnbd_smartphone_ypr")
        self.assertEqual(insp["suggested_mapping"]["gyro_x"], "GYROSCOPE Yaw (rad/s)")

    def test_custom_csv_and_configurable_mapping_persistence(self):
        """Custom CSV headers should never be assumed; explicit mappings must validate and save."""
        upload_resp = self.client.post(
            "/api/dataset/upload",
            data={"file": (io.BytesIO(CUSTOM_USER_CSV.encode("utf-8")), "custom_drive.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(upload_resp.status_code, 201)
        insp = upload_resp.get_json()["inspection"]
        self.assertIsNone(insp["detected_preset_id"])
        processed_dir = Path(self.app.config["PROCESSED_DATA_DIR"])
        models_dir = Path(self.app.config["MODELS_DIR"])
        (processed_dir / "preprocessed_imu.csv").write_text("stale trip output", encoding="utf-8")
        (models_dir / "speed_model_meta.json").write_text('{"stale":true}', encoding="utf-8")

        cfg_resp = self.client.post(
            "/api/dataset/configure",
            json={
                "source": "uploads",
                "filename": "custom_drive.csv",
                "mapping": {
                    "timestamp": "t_sec",
                    "acc_x": "ax",
                    "acc_y": "ay",
                    "acc_z": "az",
                    "gyro_x": "gx",
                    "gyro_y": "gy",
                    "gyro_z": "gz",
                    "gnss_speed": "ref_v",
                },
                "options": {"time_unit": "s", "speed_unit": "ms", "trip_id": "drive_01"},
            },
        )
        self.assertEqual(cfg_resp.status_code, 200)
        active = cfg_resp.get_json()["active_dataset"]
        self.assertEqual(active["timing"]["estimated_hz"], 10.0)
        self.assertEqual(active["timing"]["duration_seconds"], 0.2)
        self.assertEqual(active["trips_detected"], ["drive_01"])
        self.assertTrue(active["capabilities"]["has_reference_speed"])
        self.assertFalse((processed_dir / "preprocessed_imu.csv").exists())
        self.assertFalse((models_dir / "speed_model_meta.json").exists())
        archives = list((processed_dir / "history").glob("analysis-*"))
        self.assertEqual(len(archives), 1)
        self.assertTrue((archives[0] / "processed" / "preprocessed_imu.csv").is_file())
        self.assertTrue((archives[0] / "models" / "speed_model_meta.json").is_file())

        # Catalog endpoint should now report this active dataset
        files_resp = self.client.get("/api/dataset/files")
        self.assertEqual(files_resp.status_code, 200)
        self.assertEqual(files_resp.get_json()["active_dataset"]["filename"], "custom_drive.csv")
        self.assertEqual(self.client.get("/api/map-matching/status").status_code, 200)

        self.client.post("/api/dataset/clear-session")
        self.assertIsNone(self.client.get("/api/dataset/files").get_json()["active_dataset"])
        self.assertEqual(self.client.get("/api/map-matching/status").status_code, 409)

    def test_persisted_dataset_and_outputs_are_hidden_until_configured_this_session(self):
        processed_dir = Path(self.app.config["PROCESSED_DATA_DIR"])
        processed_dir.joinpath("active_dataset.json").write_text(
            '{"filename":"old-trip.csv"}', encoding="utf-8"
        )
        processed_dir.joinpath("map_matching_meta.json").write_text(
            '{"ready":true}', encoding="utf-8"
        )

        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertNotIn(b"old-trip.csv", home.data)

        dataset_files = self.client.get("/api/dataset/files")
        self.assertIsNone(dataset_files.get_json()["active_dataset"])
        self.assertEqual(self.client.get("/api/map-matching/status").status_code, 409)

    def test_upload_and_mapping_validation_errors(self):
        """Invalid files, missing required mappings, duplicate mappings, and bad columns must fail clearly."""
        # Unsupported extension
        bad_ext = self.client.post(
            "/api/dataset/upload",
            data={"file": (io.BytesIO(b"hello"), "malware.exe")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_ext.status_code, 400)

        # Empty file
        empty_file = self.client.post(
            "/api/dataset/upload",
            data={"file": (io.BytesIO(b""), "empty.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(empty_file.status_code, 400)

        # Upload valid custom file to test mapping validation errors
        self.client.post(
            "/api/dataset/upload",
            data={"file": (io.BytesIO(CUSTOM_USER_CSV.encode("utf-8")), "custom.csv")},
            content_type="multipart/form-data",
        )

        # Missing required gyroscope column
        missing_req = self.client.post(
            "/api/dataset/configure",
            json={
                "source": "uploads",
                "filename": "custom.csv",
                "mapping": {"timestamp": "t_sec", "acc_x": "ax", "acc_y": "ay", "acc_z": "az"},
            },
        )
        self.assertEqual(missing_req.status_code, 400)

        # Nonexistent column name
        nonexistent_col = self.client.post(
            "/api/dataset/configure",
            json={
                "source": "uploads",
                "filename": "custom.csv",
                "mapping": {
                    "timestamp": "t_sec",
                    "acc_x": "ax",
                    "acc_y": "ay",
                    "acc_z": "az",
                    "gyro_x": "does_not_exist",
                    "gyro_y": "gy",
                    "gyro_z": "gz",
                },
            },
        )
        self.assertEqual(nonexistent_col.status_code, 400)

        # Path traversal attempt
        traversal = self.client.post(
            "/api/dataset/inspect",
            json={"source": "uploads", "filename": "../../config.py"},
        )
        self.assertEqual(traversal.status_code, 400)


if __name__ == "__main__":
    unittest.main()
