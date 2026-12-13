"""
Phase 1 test suite for IntelliNav AI.

Verifies:
- Application factory & configuration validation
- All 10 web page routes return HTTP 200 and expected titles
- API endpoints (/api/health, /api/modules, /api/system/validate-request)
- Input validation and structured 400 / 404 error responses
"""

import unittest

from intellinav import create_app
from intellinav.dataset_session import DATASET_SESSION_KEY
from intellinav.routes.pages import NAV_ITEMS


class TestPhase1App(unittest.TestCase):
    """Integration tests for Phase 1 Flask backend and website layout."""

    def setUp(self):
        self.app = create_app("testing")
        self.client = self.app.test_client()

    def test_invalid_config_name_raises_value_error(self):
        """Passing an unknown config environment should fail clearly."""
        with self.assertRaises(ValueError):
            create_app("unknown_env")

    def test_all_pages_return_200(self):
        """Every website page (10 original + 3 edge-engine pages) should render with HTTP 200."""
        self.assertEqual(len(NAV_ITEMS), 13)
        for item in NAV_ITEMS:
            with self.subTest(page=item["path"]):
                response = self.client.get(item["path"])
                self.assertEqual(response.status_code, 200)
                self.assertIn(item["title"].encode("utf-8"), response.data)

    def test_404_html_for_unknown_web_route(self):
        """Unknown browser routes should return a 404 HTML page."""
        response = self.client.get("/this-route-does-not-exist")
        self.assertEqual(response.status_code, 404)
        self.assertIn(b"Page Not Found", response.data)

    def test_404_json_for_unknown_api_route(self):
        """Unknown /api/* routes should return structured JSON 404 errors."""
        response = self.client.get("/api/nonexistent")
        self.assertEqual(response.status_code, 404)
        payload = response.get_json()
        self.assertIsInstance(payload, dict)
        self.assertEqual(payload["error"], "Not Found")

    def test_health_endpoint(self):
        """GET /api/health should report status, directories, and library checks."""
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["status"], "ok")
        self.assertGreaterEqual(payload["phase"], 1)
        self.assertIn("directories", payload)
        self.assertIn("libraries", payload)
        self.assertTrue(payload["libraries"]["flask"])

    def test_versioned_static_assets_are_cached_immutably(self):
        response = self.client.get("/static/js/main.js?v=cache-test")
        self.assertEqual(response.status_code, 200)
        cache_control = response.headers["Cache-Control"]
        self.assertIn("max-age=31536000", cache_control)
        self.assertIn("immutable", cache_control)
        response.close()

    def test_chart_dependencies_are_preconnected_and_deferred(self):
        inactive_page = self.client.get("/imu-monitoring")
        self.assertNotIn(b"plotly-2.35.2.min.js", inactive_page.data)

        with self.client.session_transaction() as browser_session:
            browser_session[DATASET_SESSION_KEY] = True
        response = self.client.get("/imu-monitoring")
        html = response.get_data(as_text=True)
        head = html.split("</head>", 1)[0]
        self.assertIn('rel="preconnect" href="https://cdn.plot.ly"', head)
        self.assertIn('<script defer src="https://cdn.plot.ly/', html)
        self.assertIn('<script defer src="/static/js/imu_monitoring.js?', html)

    def test_modules_endpoint(self):
        """GET /api/modules should return metadata for all 13 modules."""
        response = self.client.get("/api/modules")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["total_modules"], 13)
        self.assertEqual(len(payload["modules"]), 13)

    def test_validate_request_success_and_errors(self):
        """POST /api/system/validate-request should validate inputs cleanly."""
        # Valid module ID
        ok_resp = self.client.post(
            "/api/system/validate-request",
            json={"module_id": "dashboard"},
        )
        self.assertEqual(ok_resp.status_code, 200)
        self.assertEqual(ok_resp.get_json()["status"], "validated")

        # Non-JSON request
        bad_ct = self.client.post("/api/system/validate-request", data="module_id=home")
        self.assertEqual(bad_ct.status_code, 400)

        # Missing field
        missing_field = self.client.post("/api/system/validate-request", json={})
        self.assertEqual(missing_field.status_code, 400)

        # Unknown module ID
        unknown_mod = self.client.post(
            "/api/system/validate-request",
            json={"module_id": "does_not_exist"},
        )
        self.assertEqual(unknown_mod.status_code, 404)


if __name__ == "__main__":
    unittest.main()
