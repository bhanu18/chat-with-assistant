import base64
import json
import time
from email import message_from_bytes, policy
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from jobs import gmail as jobs
from model.retries import active_metrics
from telegram_handlers.gmail import gmail_callback, preview
from tests.test_gmail import GmailCase
from tools import gmail, gmail_auth as auth


class Store:
    def __init__(self):
        self.data = {}

    async def set(self, key, value, ex, nx=False):
        if nx and key in self.data:
            return False
        self.data[key] = value
        return True

    async def getdel(self, key):
        return self.data.pop(key, None)

    async def get(self, key):
        return self.data.get(key)

    async def hset(self, key, field, value):
        self.data[field] = value


class DraftTests(GmailCase):
    def setUp(self):
        super().setUp()
        self.store = Store()
        self.enterContext(patch.object(jobs, "_client", return_value=self.store))
        token = active_metrics.set(SimpleNamespace(turn_id="turn"))
        self.addCleanup(active_metrics.reset, token)

    async def test_propose_preview_confirm_once(self):
        body = "Long body " * 500
        result = await gmail.create_email_draft("user@example.org", "Re: Meeting", body, "def")
        self.assertTrue(result["ok"])
        self.assertFalse(any(req.url.path.endswith("/drafts") for req in self.calls))
        self.assertFalse((await gmail.create_email_draft("a@example.org", "subject", "body"))["ok"])
        data = await jobs.pending(1, self.store.data["gmail_preview"])
        bot = AsyncMock()
        await preview(bot, 1, data)
        messages = bot.send_message.await_args_list
        self.assertEqual("".join(m.kwargs["text"].removeprefix("Gmail draft continued\n") for m in messages[:-1]),
                         "Gmail draft preview\nTo: user@example.org\nSubject: The meeting\n\n" + body)
        ticket = data["ticket"]
        self.assertFalse(await jobs.resolve(2, 2, ticket, True))
        self.assertTrue(await jobs.resolve(1, 1, ticket, True))
        self.assertFalse(await jobs.resolve(1, 1, ticket, True))
        self.assertIn("saved", await gmail.save_approved(1, ticket))
        self.assertIn("already used", await gmail.save_approved(1, ticket))
        writes = [req for req in self.calls if req.method == "POST" and str(req.url) != auth.TOKEN_URL]
        self.assertEqual([str(req.url) for req in writes], [auth.BASE + "/drafts"])
        msg = json.loads(writes[0].content)["message"]
        self.assertEqual(msg["threadId"], "def")
        mail = message_from_bytes(base64.urlsafe_b64decode(msg["raw"]), policy=policy.default)
        self.assertEqual(mail["Subject"], "The meeting")
        self.assertEqual(mail["References"], "<abc@example.org>")
        self.assertEqual(mail["In-Reply-To"], "<abc@example.org>")
        self.assertEqual(mail.get_content(), body + "\n")

    async def test_denied_cancel_and_stale(self):
        self.assertFalse((await gmail.create_email_draft("a@b.org\nBcc: x@y.z", "test", "text"))["ok"])
        self.assertFalse((await gmail.create_email_draft("a@b.org", "x\r\nBcc: x@y.z", "text"))["ok"])
        await gmail.create_email_draft("a@b.org", "test", "text")
        ticket = self.store.data["gmail_preview"]
        query = SimpleNamespace(from_user=SimpleNamespace(id=1), data="gmail:cancel:" + ticket,
                                answer=AsyncMock(), edit_message_reply_markup=AsyncMock())
        update = SimpleNamespace(callback_query=query, effective_chat=SimpleNamespace(type="private", id=1))
        with (patch("telegram_handlers.gmail.is_allowed", return_value=True),
              patch("telegram_handlers.gmail.submit_run") as submit):
            await gmail_callback(update, SimpleNamespace(bot=AsyncMock()))
            submit.assert_not_awaited()
        self.assertFalse(await jobs.resolve(1, 1, ticket, True))
        self.assertFalse(self.calls)
        await jobs.propose(1, "other", {"connection": "old", "to": "a@b.org", "subject": "s", "body": "b"})
        ticket = self.store.data["gmail_preview"]
        self.assertTrue(await jobs.resolve(1, 1, ticket, True))
        self.assertIn("changed", await gmail.save_approved(1, ticket))
        self.assertFalse(self.calls)

    async def test_expired_and_read_only(self):
        await jobs.propose(1, "old", {})
        ticket = self.store.data["gmail_preview"]
        with patch("jobs.gmail.time.time", return_value=time.time() + 610):
            self.assertFalse(await jobs.resolve(1, 1, ticket, True))
        auth.replace(self.folder, 1, auth.connection(self.folder, 1)["id"], dict(self.record, scopes=[auth.READ]))
        self.assertFalse((await gmail.create_email_draft("a@b.org", "test", "text"))["ok"])
        self.assertFalse(self.calls)
