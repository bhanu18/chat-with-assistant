"""Exercise browser roles with synthetic Telegram identities and local grants."""

import os
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from fastapi.testclient import TestClient

from frontend.server import create_app, launch
from tests.test_gmail import GmailCase
from tools import gmail_auth as auth


class FrontendAccessTests(GmailCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.dict(os.environ, OWNER_TELEGRAM_IDS="3, 4"))
        self.allowlist = self.folder / "allowed_users.json"
        self.allowlist.write_text('{"allowed_user_ids": [1, 2]}')
        host = "127.0.0.1:8150"
        origin = "http://" + host
        self.consume = self.enterContext(patch("frontend.api.gmail.consume"))
        self.client = self.enterContext(TestClient(
            create_app(self.folder, host=host, session="local"), base_url=origin, headers={"Origin": origin}))

    def login(self, uid):
        self.consume.return_value = uid
        response = self.client.post("/api/login", json={"code": "fixture"})
        self.assertEqual(response.status_code, 200)
        return response.json()["session"]

    def post(self, session, endpoint, **fields):
        return self.client.post("/api/" + endpoint, headers={"X-Session": session}, json=fields)

    def test_login_requires_local_origin_and_current_membership(self):
        response = self.client.post("/api/login", headers={"Origin": "https://other.test"}, json={"code": "fixture"})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.post("", "login", role="admin", code="fixture").status_code, 400)
        self.consume.assert_not_awaited()
        self.consume.return_value = 9
        self.assertEqual(self.post("", "login", code="fixture").status_code, 403)
        user = self.login(1)
        self.assertEqual(self.post(user, "session").json()["role"], "user")
        self.allowlist.write_text('{"allowed_user_ids": []}')
        self.assertEqual(self.post(user, "gmail", action="status").status_code, 403)
        self.allowlist.write_text('{"allowed_user_ids": [1]}')
        self.assertEqual(self.post(user, "session").status_code, 403)

    def test_admin_inventory_includes_unavailable_and_removed_grants_only_as_metadata(self):
        auth.replace(self.folder, 6, None, dict(self.record, scopes=[auth.READ]))
        auth.directory(self.folder, 2).mkdir()
        (auth.directory(self.folder, 2) / "default.enc").write_bytes(b"broken")
        auth.directory(self.folder, 5).mkdir()
        for admin in [self.login(4), "local"]:
            self.assertEqual(self.post(admin, "session").json()["role"], "admin")
            response = self.post(admin, "connections")
            rows = {row["telegram"]: row for row in response.json()["accounts"]}
            self.assertEqual(set(rows), {"1", "2", "3", "4", "6"})
            self.assertEqual(rows["1"]["status"], "drafts")
            self.assertEqual(rows["2"]["status"], "unavailable")
            self.assertEqual(rows["3"]["status"], "disconnected")
            self.assertEqual(rows["6"]["status"], "read")
            self.assertFalse(rows["6"]["allowed"])
            self.assertNotIn("private_refresh", response.text)
            self.assertNotIn("person@", response.text)
        self.assertEqual(self.post("local", "gmail", action="status").status_code, 403)

    def test_training_route_is_absent_even_for_admins(self):
        for admin in (self.login(3), "local"):
            for action in ("accounts", "preview", "export", "remove"):
                self.assertEqual(self.post(admin, "finetune", action=action).status_code, 404)
        self.assertFalse((self.folder / "fine-tuning").exists())
        self.assertFalse((self.folder / "checkpoints.sqlite").exists())

    def test_only_public_connection_assets_are_served(self):
        frontend = Path(__file__).resolve().parents[1] / "frontend"
        for url, name in (("/", "index.html"), ("/app.js", "app.js"), ("/style.css", "style.css")):
            response = self.client.get(url, headers={"Origin": ""})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, (frontend / name).read_bytes())
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            self.assertNotRegex(response.text.lower(), r"training|finetune")
        for url in ("/server.py", "/api/gmail.py", "/.env", "/docs", "/openapi.json"):
            self.assertEqual(self.client.get(url, headers={"X-Session": "local"}).status_code, 404)

    def test_local_origin_session_and_payload_validation(self):
        for headers in ({"Origin": "https://other.test"}, {"X-Session": "wrong"}, {"Host": "other.test"}):
            response = self.client.post("/api/connections", json={}, headers={"X-Session": "local", **headers})
            self.assertEqual(response.status_code, 403)
            self.assertEqual(response.headers["Cache-Control"], "no-store")
        for action in ("private-input", "private-input" * 3000):
            response = self.post("local", "gmail", action=action)
            self.assertEqual(response.status_code, 400)
            self.assertNotIn("private-input", response.text)

    def test_server_starts_without_loading_the_exporter(self):
        with (patch.dict(os.environ, {"DATA_DIR": str(self.folder)}),
              patch("frontend.server.load_dotenv"),
              patch("frontend.server.webbrowser.open", return_value=True),
              patch("frontend.server.uvicorn.Server.run") as run,
              patch("scripts.finetune.exporter.Exporter") as exporter):
            launch()
            run.assert_called_once()
            self.assertEqual(len(run.call_args.kwargs["sockets"]), 1)
            exporter.assert_not_called()
        self.assertFalse((self.folder / "checkpoints.sqlite").exists())

    def test_users_cannot_access_admin_routes_or_select_another_account(self):
        first, second, admin = self.login(1), self.login(2), self.login(3)
        for token in ("", "unknown", first, second):
            self.assertEqual(self.post(token, "connections").status_code, 403)
            for action in ("accounts", "preview", "export", "remove"):
                self.assertEqual(self.post(token, "finetune", action=action).status_code, 403)
        own = self.post(first, "gmail", action="status").json()
        self.assertEqual(own["address"], "p•••@example.org")
        self.assertEqual(self.post(second, "gmail", action="status").json()["address"], "")
        for token in (second, admin, self.login(1)):
            self.assertEqual(self.post(token, "gmail", action="status", telegram="1").status_code, 400)
            for action in ("status", "read", "compose", "disconnect", "confirm"):
                result = self.post(token, "gmail", action=action, flow=own["flow"])
                self.assertEqual(result.status_code, 400)
                self.assertNotIn("example.org", result.text)
        self.assertIsNotNone(auth.connection(self.folder, 1))

    def test_logout_invalidates_pending_google_state_and_expiry_blocks_admin(self):
        user, admin = self.login(1), self.login(3)
        flow = self.post(user, "gmail", action="status").json()["flow"]
        url = self.post(user, "gmail", action="read", flow=flow).json()["url"]
        state = parse_qs(urlparse(url).query)["state"][0]
        self.assertTrue(self.post(user, "logout").json()["ok"])
        self.assertEqual(self.post(user, "session").status_code, 403)
        self.assertEqual(self.client.get("/api/gmail/callback", params={"state": state}).status_code, 400)
        with patch("frontend.access.time") as clock:
            clock.monotonic.return_value = float("inf")
            self.assertEqual(self.post(admin, "connections").status_code, 403)
