"""Edge-engine web pages and API."""

import unittest
from pathlib import Path

from intellinav import create_app

ROOT = Path(__file__).resolve().parents[1]
HAVE_DATA = (ROOT / "data" / "raw" / "iovnbd_sync").is_dir()


class TestEngineWeb(unittest.TestCase):
    def setUp(self):
        self.client = create_app("testing").test_client()

    def test_trips_api_lists_split(self):
        d = self.client.get("/api/engine/trips").get_json()
        self.assertIn("Vta17", [t["name"] for t in d["trips"]])

    def test_unknown_download_404(self):
        self.assertEqual(self.client.get("/downloads/../../config.py").status_code, 404)
        self.assertEqual(self.client.get("/downloads/nope.bin").status_code, 404)

    def test_engine_run_rejects_unknown_trip(self):
        self.assertEqual(self.client.get("/api/engine/run?trip=etc").status_code, 400)

    @unittest.skipUnless(HAVE_DATA, "IO-VNBD data not downloaded")
    def test_engine_run_returns_blackout_metrics(self):
        d = self.client.get("/api/engine/run?trip=Vta17&start=200&duration=30").get_json()
        self.assertGreater(d["outage_distance_m"], 50)
        self.assertTrue(any(p[2] == 1 for p in d["engine"]))
        self.assertLess(d["drift_pct"], 100)

    def test_calibration_page_renders(self):
        r = self.client.get("/calibration-ai")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Calibration", r.data)

    def test_insight_rejects_unknown_trip(self):
        self.assertEqual(self.client.get("/api/engine/insight?trip=etc").status_code, 400)

    @unittest.skipUnless(HAVE_DATA, "IO-VNBD data not downloaded")
    def test_insight_returns_series(self):
        d = self.client.get("/api/engine/insight?trip=Vta17&seconds=120").get_json()
        self.assertGreater(len(d["t"]), 60)
        self.assertEqual(len(d["t"]), len(d["ai_speed"]))
        self.assertTrue(all(0 <= p <= 1 for p in d["p_stationary"] if p is not None))


if __name__ == "__main__":
    unittest.main()
