import json
import os
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse
from unittest.mock import AsyncMock, patch

import httpx
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from frontend.server import create_app
from telegram_handlers.gmail import gmail_command
from telegram_helpers.messages import compose_text
from tests.test_gmail import GmailCase
from tools import gmail_auth as auth


class ConnectionTests(GmailCase):
    def test_key_directory_exists_before_lock_on_fresh_checkout(self):
        from scripts import gmail_key
        root = self.folder / "fresh"
        root.mkdir()
        env = root / ".env"
        env.write_text("EXAMPLE=kept\n")
        lock = gmail_key.FileLock

        def acquire(path, timeout):
            self.assertTrue((root / "data").is_dir())
            return lock(path, timeout=timeout)

        with patch.object(gmail_key, "FileLock", side_effect=acquire):
            self.assertTrue(gmail_key.initialize(env))
        self.assertIn("GMAIL_TOKEN_ENCRYPTION_KEY=", env.read_text())

    def test_key_initialization_preserves_existing_settings_and_key(self):
        from scripts.gmail_key import initialize
        env = self.folder / ".env"
        env.write_text("EXAMPLE=kept\nGMAIL_TOKEN_ENCRYPTION_KEY=\n")
        self.assertTrue(initialize(env))
        first = env.read_text()
        self.assertIn("EXAMPLE=kept", first)
        self.assertFalse(initialize(env))
        self.assertEqual(first, env.read_text())

    async def test_pairing_button_copies_only_the_code_in_private_chat(self):
        reply = AsyncMock()
        update = SimpleNamespace(message=SimpleNamespace(reply_text=reply),
                                 effective_user=SimpleNamespace(id=21),
                                 effective_chat=SimpleNamespace(type="group", id=-1))
        with (patch("telegram_handlers.gmail.require_allowed", return_value=True),
              patch("telegram_handlers.gmail.issue_code", return_value="sample") as issue):
            await gmail_command(update, None)
            issue.assert_not_awaited()
            self.assertNotIn("reply_markup", reply.await_args.kwargs)
            update.effective_chat = SimpleNamespace(type="private", id=21)
            await gmail_command(update, None)
            issue.assert_awaited_once_with(21)
        options = reply.await_args.kwargs
        self.assertTrue(options["protect_content"])
        button = options["reply_markup"].to_dict()["inline_keyboard"][0][0]
        self.assertEqual(button["copy_text"], {"text": "sample"})
        self.assertNotIn("callback_data", button)
        for text in (reply.await_args.args[0], "Telegram user 21\nPairing code: sample"):
            message = SimpleNamespace(forward_origin=None, reply_to_message=SimpleNamespace(text=text))
            prompt = compose_text(message, "What time is it?")
            self.assertNotIn("sample", prompt)
            self.assertNotIn("Telegram user 21", prompt)
            self.assertIn("What time is it?", prompt)

    async def test_pairing_is_one_use(self):
        from frontend.api.gmail import consume
        from jobs.gmail import issue_code
        redis = AsyncMock()
        redis.__aenter__.return_value = redis
        redis.getdel.side_effect = ["21", None]
        with (patch.dict(os.environ, REDIS_URL="redis://127.0.0.1"),
              patch("jobs.gmail._client", return_value=redis),
              patch("frontend.api.gmail.Redis.from_url", return_value=redis)):
            code = await issue_code(21)
            self.assertEqual(redis.set.await_args.kwargs["ex"], 300)
            self.assertNotIn(code, redis.set.await_args.args[0])
            self.assertEqual(await consume(code), 21)
            self.assertEqual(redis.getdel.await_args.args[0], redis.set.await_args.args[0])
            with self.assertRaises(auth.GmailError):
                await consume(code)

    def test_cipher_and_binding(self):
        path = auth.directory(self.folder, 1) / "default.enc"
        for field in ("email", "refresh_token"):
            self.assertNotIn(self.record[field].encode(), path.read_bytes())
        other = auth.directory(self.folder, 2)
        other.mkdir()
        (other / path.name).write_bytes(path.read_bytes())
        with self.assertRaises(auth.GmailError):
            auth.connection(self.folder, 2)
        with patch.dict(os.environ, GMAIL_TOKEN_ENCRYPTION_KEY=Fernet.generate_key().decode()):
            with self.assertRaises(auth.GmailError):
                auth.connection(self.folder, 1)
        path.write_bytes(b"broken")
        with self.assertRaises(auth.GmailError):
            auth.connection(self.folder, 1)

    def test_oauth_pair_callback_confirm_disconnect(self):
        def google(req):
            if str(req.url) == auth.TOKEN_URL:
                self.assertIn("code_verifier", parse_qs(req.content.decode()))
                return httpx.Response(200, json={"access_token": "access-private", "scope": auth.READ,
                                                "refresh_token": "refresh-private"})
            self.assertEqual(str(req.url), auth.BASE + "/profile")
            return httpx.Response(200, json={"emailAddress": "user@example.org"})
        self.respond = google
        host = "127.0.0.1:8150"
        origin = "http://" + host
        (self.folder / "allowed_users.json").write_text('{"allowed_user_ids": [2]}')
        with (TestClient(create_app(self.folder, host=host), base_url=origin) as client,
              patch("frontend.api.gmail.consume", return_value=2)):
            def post(action, **kw):
                return client.post("/api/gmail", json={"action": action, **kw}).json()

            client.headers["Origin"] = origin
            self.assertEqual(client.post("/api/gmail", json={"action": "status"}).status_code, 403)
            client.headers["X-Session"] = client.post("/api/login", json={"code": "sample"}).json()["session"]
            self.assertIn("error", post("status", flow="expired"))
            flow = post("status")["flow"]
            params = parse_qs(urlparse(post("read", flow=flow)["url"]).query)
            self.assertEqual(params["scope"], [auth.READ])
            self.assertEqual(params["code_challenge_method"], ["S256"])
            url = params["redirect_uri"][0]
            self.assertEqual(client.get(url, params={"state": "x"}).status_code, 400)
            query = {"state": params["state"][0], "code": "sample"}
            response = client.get(url, params=query, follow_redirects=False)
            self.assertEqual(response.headers["location"], "/?gmail=confirm")
            self.assertEqual(client.get(url, params=query).status_code, 400)
            self.assertIsNone(auth.connection(self.folder, 2))
            pending = post("status", flow=flow)
            self.assertEqual(pending["pending"], "user@example.org")
            self.assertNotIn("private", json.dumps(pending))
            self.assertTrue(post("confirm", flow=flow)["saved"])
            self.assertEqual(auth.connection(self.folder, 2)["scopes"], [auth.READ])
            self.assertIn("error", post("confirm", flow=flow))
            flow = post("status")["flow"]
            scopes = parse_qs(urlparse(post("compose", flow=flow)["url"]).query)["scope"][0]
            self.assertIn(auth.COMPOSE, scopes)
            self.assertFalse(post("disconnect", flow=flow)["saved"])
            self.assertIsNone(auth.connection(self.folder, 2))

    async def test_tracing_is_scoped_and_stays_disabled_after_disconnect(self):
        from workers import queue
        from langsmith import get_tracing_context, tracing_context
        seen = []

        async def capture(*args):
            seen.append(get_tracing_context()["enabled"])

        job = {"job_type": "chat", "private": True, "user_id": 1, "chat_id": 1}
        with (tracing_context(enabled=True),
              patch.object(queue, "claim_run", return_value=True),
              patch.object(queue, "read_job", return_value=job),
              patch.object(queue, "_answer", side_effect=capture)):
            for uid in (1, 1, 2):
                job.update(user_id=uid, chat_id=uid)
                await queue.process_run("a", {"data_dir": self.folder}, None, None, None)
                if len(seen) == 1:
                    auth.replace(self.folder, 1, auth.connection(self.folder, 1)["id"], None)
        self.assertEqual(seen[:2], [False, False])
        self.assertIs(seen[-1], True)
