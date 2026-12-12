"""
Phase 7 test suite for IntelliNav AI: OpenStreetMap Road-Network Map Matching.
"""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import requests

from intellinav import create_app
from intellinav.dataset_session import DATASET_SESSION_KEY
from intellinav.services.dead_reckoning import enu_to_latlon
from intellinav.services.map_matching import MapMatchingError, OVERPASS_URLS, _compute_bbox


class TestPhase7MapMatching(unittest.TestCase):
    """Tests for Overpass OSM parsing, Viterbi HMM snapping, caching, and validation."""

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

    def _prepare_dr_and_ekf(
        self,
        include_gnss: bool = True,
        run_ekf: bool = True,
        east_offset_m: float = 0.0,
        north_offset_m: float = 0.0,
    ):
        """
        Create a 10 Hz, 10-second L-shaped trip:
        - t in [0, 5]: straight East (0..50 m East, North=0)
        - t in (5, 10]: straight North (East=50 m, 0..50 m North)
        """
        dt = 0.1
        t = np.round(np.arange(0.0, 10.01, dt), 2)
        n = len(t)
        speed = np.full(n, 10.0)
        omega_z = np.zeros(n)

        # True road path: East from 0..50, then North from 0..50
        east_true = np.where(t <= 5.0, 10.0 * t, 50.0)
        north_true = np.where(t <= 5.0, 0.0, 10.0 * (t - 5.0))
        # Sharp turn around t = 5.0s
        omega_z[50] = (math.pi / 2.0) / dt

        imu_df = pd.DataFrame(
            {
                "t_sec": t,
                "gyro_aligned_z": omega_z,
                "stationary_flag": np.zeros(n, dtype=int),
            }
        )
        if include_gnss:
            lat, lon = enu_to_latlon(east_true, north_true, 52.40, -1.50)
            imu_df["ref_lat"] = lat
            imu_df["ref_lon"] = lon

        pred_df = pd.DataFrame({"t_sec": t, "pred_speed_ms": speed})
        proc_dir = Path(self.app.config["PROCESSED_DATA_DIR"])
        imu_df.to_csv(proc_dir / "preprocessed_imu.csv", index=False)
        pred_df.to_csv(proc_dir / "predicted_speed.csv", index=False)

        dr_resp = self.client.post(
            "/api/dead-reckoning/run",
            json={"outage_start_sec": 2.0, "outage_end_sec": 8.0, "gyro_yaw_sign": 1},
        )
        self.assertEqual(dr_resp.status_code, 200)

        if include_gnss and run_ekf:
            ekf_resp = self.client.post("/api/fusion/run", json={})
            self.assertEqual(ekf_resp.status_code, 200)
            if east_offset_m != 0.0 or north_offset_m != 0.0:
                ekf_df = pd.read_csv(proc_dir / "ekf_fusion.csv")
                # Shift EKF trajectory laterally off the road to test map snapping recovery
                ekf_df["ekf_east_m"] = ekf_df["ekf_east_m"] + east_offset_m
                ekf_df["ekf_north_m"] = ekf_df["ekf_north_m"] + north_offset_m
                new_lat, new_lon = enu_to_latlon(
                    ekf_df["ekf_east_m"].to_numpy(dtype=float),
                    ekf_df["ekf_north_m"].to_numpy(dtype=float),
                    52.40,
                    -1.50,
                )
                ekf_df["ekf_lat"] = new_lat
                ekf_df["ekf_lon"] = new_lon
                ekf_df["ekf_error_m"] = np.hypot(
                    ekf_df["ekf_east_m"] - ekf_df["ref_east_m"],
                    ekf_df["ekf_north_m"] - ekf_df["ref_north_m"],
                )
                ekf_df.to_csv(proc_dir / "ekf_fusion.csv", index=False)

    def _build_mock_overpass_json(self) -> dict:
        """Build an Overpass JSON response matching the L-shaped road + a parallel side street."""
        # Main road: (0,0) -> (50,0) -> (50,50) in ENU
        m_lat, m_lon = enu_to_latlon(
            np.array([0.0, 50.0, 50.0]),
            np.array([0.0, 0.0, 50.0]),
            52.40,
            -1.50,
        )
        # Parallel side street 35 m North of the Eastbound leg: (0,35) -> (50,35)
        s_lat, s_lon = enu_to_latlon(
            np.array([0.0, 50.0]),
            np.array([35.0, 35.0]),
            52.40,
            -1.50,
        )
        return {
            "elements": [
                {
                    "type": "way",
                    "id": 1001,
                    "tags": {"name": "Coventry Ring Road", "highway": "primary"},
                    "geometry": [
                        {"lat": float(m_lat[0]), "lon": float(m_lon[0])},
                        {"lat": float(m_lat[1]), "lon": float(m_lon[1])},
                        {"lat": float(m_lat[2]), "lon": float(m_lon[2])},
                    ],
                },
                {
                    "type": "way",
                    "id": 1002,
                    "tags": {"name": "Side Service Lane", "highway": "residential"},
                    "geometry": [
                        {"lat": float(s_lat[0]), "lon": float(s_lon[0])},
                        {"lat": float(s_lat[1]), "lon": float(s_lon[1])},
                    ],
                },
            ]
        }

    def test_prerequisites_and_parameter_validation(self):
        """Missing DR, missing GNSS coords, bad JSON, and invalid parameters return HTTP 400."""
        s0 = self.client.get("/api/map-matching/status")
        self.assertEqual(s0.status_code, 200)
        self.assertFalse(s0.get_json()["ready"])

        self.assertEqual(self.client.post("/api/map-matching/run", json={}).status_code, 400)
        self.assertEqual(self.client.post("/api/map-matching/run", data="bad").status_code, 400)

        self._prepare_dr_and_ekf(include_gnss=False, run_ekf=False)
        self.assertEqual(self.client.post("/api/map-matching/run", json={}).status_code, 400)

        self._prepare_dr_and_ekf(include_gnss=True, run_ekf=True)
        for bad_payload in (
            {"source_trajectory": "gps_magic"},
            {"max_snap_distance_m": 0},
            {"sigma_z_m": -5},
            {"heading_weight": -1},
            {"bbox_padding_m": 5},
        ):
            with self.subTest(payload=bad_payload):
                resp = self.client.post("/api/map-matching/run", json=bad_payload)
                self.assertEqual(resp.status_code, 400)

    def test_viterbi_osm_map_matching_caching_and_offroad_guard(self):
        """
        Viterbi HMM matching snaps laterally shifted trajectory onto the OSM road,
        caches Overpass results, and leaves points unmatched if beyond max_snap_distance_m.
        """
        self._prepare_dr_and_ekf(
            include_gnss=True,
            run_ekf=True,
            east_offset_m=8.0,
            north_offset_m=-8.0,
        )
        mock_payload = self._build_mock_overpass_json()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = json.dumps(mock_payload)
        mock_resp.json.return_value = mock_payload

        with patch("intellinav.services.map_matching.requests.post", return_value=mock_resp) as post_mock:
            resp1 = self.client.post(
                "/api/map-matching/run",
                json={"source_trajectory": "ekf", "max_snap_distance_m": 30.0},
            )
            self.assertEqual(resp1.status_code, 200)
            self.assertEqual(post_mock.call_count, 1)
            # Verify timeout=90, User-Agent, out geom, and (south,west,north,east) bbox order
            call_kwargs = post_mock.call_args.kwargs
            self.assertEqual(call_kwargs["timeout"], 90)
            self.assertIn("User-Agent", call_kwargs["headers"])
            self.assertIn("[out:json][timeout:90];", call_kwargs["data"]["data"])
            self.assertIn("out geom;", call_kwargs["data"]["data"])

        d1 = resp1.get_json()
        self.assertEqual(d1["status"], "matched")
        self.assertTrue(d1["ready"])
        self.assertEqual(d1["meta"]["osm_source"], "overpass_live")
        self.assertEqual(d1["meta"]["snap_rate_pct"], 100.0)
        self.assertIn("Coventry Ring Road", d1["meta"]["unique_roads_matched"])

        # Lateral offset of (8, 8) m -> source error ~11.3 m; snapping onto the road cuts error significantly
        src_rmse = d1["meta"]["metrics"]["full_trip"]["source"]["rmse_m"]
        mm_rmse = d1["meta"]["metrics"]["full_trip"]["map_matched"]["rmse_m"]
        self.assertLess(mm_rmse, src_rmse)

        # Second run with refresh_osm=False must reuse local cache without hitting Overpass
        with patch("intellinav.services.map_matching.requests.post") as post_mock2:
            resp2 = self.client.post(
                "/api/map-matching/run",
                json={"source_trajectory": "ekf", "max_snap_distance_m": 2.0, "refresh_osm": False},
            )
            self.assertEqual(resp2.status_code, 200)
            post_mock2.assert_not_called()

        d2 = resp2.get_json()
        self.assertEqual(d2["meta"]["osm_source"], "overpass_cached")
        # With max_snap_distance_m = 2.0 m and 8 m offset, points remain cleanly unmatched
        self.assertEqual(d2["meta"]["snapped_count"], 0)

        # Check web pages render cleanly with Phase 7 metadata
        mm_page = self.client.get("/map-matching")
        self.assertEqual(mm_page.status_code, 200)
        self.assertIn(b"leaflet", mm_page.data.lower())

        dash_page = self.client.get("/dashboard")
        self.assertEqual(dash_page.status_code, 200)
        self.assertIn(b"Map-Matched + EKF", dash_page.data)

    def test_overpass_failure_never_fabricates_roads(self):
        """If all 3 Overpass mirrors fail and no cache exists, surface real status/snippet without fabricating."""
        self._prepare_dr_and_ekf(include_gnss=True, run_ekf=True)
        bad_html = MagicMock()
        bad_html.status_code = 429
        bad_html.text = "<html><body>Too Many Requests on Overpass</body></html>"
        bad_html.json.side_effect = AssertionError(".json() must not be called on non-200 or non-JSON")

        with (
            patch("intellinav.services.map_matching.time.sleep") as sleep_mock,
            patch("intellinav.services.map_matching.requests.post", return_value=bad_html) as post_mock,
        ):
            resp = self.client.post("/api/map-matching/run", json={"refresh_osm": True})
            self.assertEqual(resp.status_code, 400)
            msg = resp.get_json()["message"]
            self.assertIn("HTTP 429", msg)
            self.assertIn("Too Many Requests", msg)
            self.assertNotIn("Expecting value", msg)
            # 3 mirrors * 3 retries = 9 attempts; 2 backoffs per mirror = 6 sleeps
            self.assertEqual(post_mock.call_count, 3 * len(OVERPASS_URLS))
            self.assertEqual(sleep_mock.call_count, 2 * len(OVERPASS_URLS))

    def test_non_json_200_mirror_failover_and_stale_cache_fallback(self):
        """
        Non-JSON HTTP 200 responses must not call .json(); failover must try all 3 mirrors
        and fall back to cached roads when all servers fail.
        """
        self._prepare_dr_and_ekf(include_gnss=True, run_ekf=True)
        xml_200 = MagicMock()
        xml_200.status_code = 200
        xml_200.text = "<?xml version='1.0'?><osm><remark>rate limited</remark></osm>"
        xml_200.json.side_effect = AssertionError(".json() must not be called when text does not start with '{'")

        good_payload = self._build_mock_overpass_json()
        good_resp = MagicMock()
        good_resp.status_code = 200
        good_resp.text = json.dumps(good_payload)
        good_resp.json.return_value = good_payload

        # Fail 3 times on mirror 1, 3 times on mirror 2, succeed on mirror 3 (private.coffee)
        side_effects = [xml_200] * 6 + [good_resp]
        with (
            patch("intellinav.services.map_matching.time.sleep"),
            patch("intellinav.services.map_matching.requests.post", side_effect=side_effects) as post_mock,
        ):
            resp1 = self.client.post("/api/map-matching/run", json={"refresh_osm": True})
            self.assertEqual(resp1.status_code, 200)
            self.assertEqual(resp1.get_json()["meta"]["osm_source"], "overpass_live")
            self.assertEqual(post_mock.call_args_list[-1].args[0], OVERPASS_URLS[2])

        # Now simulate all 3 mirrors failing even with refresh_osm=True -> fall back to cached roads
        with (
            patch("intellinav.services.map_matching.time.sleep"),
            patch(
                "intellinav.services.map_matching.requests.post",
                side_effect=requests.Timeout("Timed out"),
            ),
        ):
            resp2 = self.client.post("/api/map-matching/run", json={"refresh_osm": True})
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(resp2.get_json()["meta"]["osm_source"], "overpass_cached_fallback")

    def test_bbox_rejects_nan_and_zero_coordinates(self):
        """Bounding box calculation must reject NaN and (0, 0) coordinates and order south,west,north,east."""
        with self.assertRaises(MapMatchingError):
            _compute_bbox(np.array([0.0, np.nan]), np.array([0.0, np.nan]), padding_m=150.0)

        bbox = _compute_bbox(np.array([52.40, 52.41]), np.array([-1.51, -1.50]), padding_m=150.0)
        self.assertLess(bbox["south"], bbox["north"])
        self.assertLess(bbox["west"], bbox["east"])


if __name__ == "__main__":
    unittest.main()
