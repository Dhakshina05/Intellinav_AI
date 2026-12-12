"""Security tests for administrator authentication and CSRF protection."""

import re
import unittest
from unittest.mock import patch

from intellinav import create_app
from intellinav.dataset_session import DATASET_SESSION_KEY
from config import DevelopmentConfig
from werkzeug.security import generate_password_hash


class TestAdministratorAuthentication(unittest.TestCase):
    def setUp(self):
        self.app = create_app("testing")
        self.app.config.update(
            AUTH_ENABLED=True,
            ADMIN_USERNAME="admin",
            ADMIN_PASSWORD_HASH=generate_password_hash("correct-horse-battery"),
        )
        self.client = self.app.test_client()

    def _login_csrf_token(self):
        response = self.client.get("/login")
        self.assertEqual(response.status_code, 200)
        match = re.search(rb'name="csrf_token" value="([^"]+)"', response.data)
        self.assertIsNotNone(match)
        return match.group(1).decode("ascii")

    def test_authentication_protects_pages_and_apis(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 302)
        self.assertIn("/login", page.headers["Location"])

        api = self.client.get("/api/health")
        self.assertEqual(api.status_code, 401)
        self.assertEqual(api.get_json()["error"], "Unauthorized")

        static_asset = self.client.get("/static/js/main.js")
        self.assertEqual(static_asset.status_code, 200)
        static_asset.close()

    def test_application_refuses_missing_authentication_secrets(self):
        with patch.object(DevelopmentConfig, "SECRET_KEY", None):
            with self.assertRaisesRegex(RuntimeError, "SECRET_KEY"):
                create_app("development")

        with (
            patch.object(DevelopmentConfig, "SECRET_KEY", "a" * 64),
            patch.object(DevelopmentConfig, "ADMIN_USERNAME", "admin"),
            patch.object(DevelopmentConfig, "ADMIN_PASSWORD_HASH", None),
        ):
            with self.assertRaisesRegex(RuntimeError, "ADMIN_USERNAME and ADMIN_PASSWORD_HASH"):
                create_app("development")

    def test_login_csrf_api_csrf_and_logout(self):
        token = self._login_csrf_token()
        missing_csrf = self.client.post(
            "/login", data={"username": "admin", "password": "correct-horse-battery"}
        )
        self.assertEqual(missing_csrf.status_code, 403)

        with self.client.session_transaction() as browser_session:
            browser_session[DATASET_SESSION_KEY] = True
        login = self.client.post(
            "/login",
            data={
                "username": "admin",
                "password": "correct-horse-battery",
                "csrf_token": token,
            },
        )
        self.assertEqual(login.status_code, 302)
        authenticated_page = self.client.get("/")
        self.assertEqual(authenticated_page.status_code, 200)
        self.assertIn(b"Not configured", authenticated_page.data)
        self.assertEqual(self.client.get("/api/map-matching/status").status_code, 409)
        csrf_match = re.search(rb'<meta name="csrf-token" content="([^"]+)"', authenticated_page.data)
        self.assertIsNotNone(csrf_match)
        token = csrf_match.group(1).decode("ascii")
        self.assertEqual(self.client.get("/api/health").status_code, 200)

        no_api_csrf = self.client.post(
            "/api/system/validate-request", json={"module_id": "speed_prediction"}
        )
        self.assertEqual(no_api_csrf.status_code, 403)

        valid_api = self.client.post(
            "/api/system/validate-request",
            json={"module_id": "speed_prediction"},
            headers={"X-CSRF-Token": token},
        )
        self.assertEqual(valid_api.status_code, 200)

        logout = self.client.post("/logout", data={"csrf_token": token})
        self.assertEqual(logout.status_code, 302)
        self.assertEqual(self.client.get("/api/health").status_code, 401)

    def test_clear_trip_control_is_visible_and_clears_authenticated_session(self):
        login_token = self._login_csrf_token()
        login = self.client.post(
            "/login",
            data={
                "username": "admin",
                "password": "correct-horse-battery",
                "csrf_token": login_token,
            },
        )
        self.assertEqual(login.status_code, 302)

        with self.client.session_transaction() as browser_session:
            browser_session[DATASET_SESSION_KEY] = True

        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b'aria-label="Clear selected trip"', page.data)
        csrf_match = re.search(rb'<meta name="csrf-token" content="([^"]+)"', page.data)
        self.assertIsNotNone(csrf_match)

        cleared = self.client.post(
            "/api/dataset/clear-session",
            data={"csrf_token": csrf_match.group(1).decode("ascii")},
        )
        self.assertEqual(cleared.status_code, 302)
        self.assertTrue(cleared.headers["Location"].endswith("/"))
        with self.client.session_transaction() as browser_session:
            self.assertNotIn(DATASET_SESSION_KEY, browser_session)

        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertNotIn(b'aria-label="Clear selected trip"', home.data)


if __name__ == "__main__":
    unittest.main()
