from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from telegram_handlers import commands
from telegram_helpers import allowlist


class CommandTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(allowlist, "OWNER_IDS", {1}))
        self.enterContext(patch.object(allowlist, "ALLOWED_USERS", {2}))

    async def reply(self, handler, uid):
        send = AsyncMock()
        update = SimpleNamespace(effective_user=SimpleNamespace(id=uid, first_name="Test"),
                                 message=SimpleNamespace(reply_text=send))
        await handler(update, SimpleNamespace(args=["3"]))
        send.assert_awaited_once()
        return send.await_args.args[0]

    async def test_only_owners_see_access_commands(self):
        for handler in (commands.start, commands.help_cmd):
            for uid in (1, 2, 3):
                with self.subTest(handler=handler.__name__, uid=uid):
                    text = await self.reply(handler, uid)
                    for command in ("/allow", "/deny"):
                        self.assertEqual(command in text, uid == 1)
                    for command in ("/gmail", "/users"):
                        self.assertEqual(command in text, uid in (1, 2))
                    if uid == 3:
                        self.assertIn("`3`", text)

    async def test_non_owner_cannot_change_access_by_typing_command(self):
        with patch.object(commands, "allow_user") as allow, patch.object(commands, "deny_user") as deny:
            for handler in (commands.allow_cmd, commands.deny_cmd):
                self.assertIn("Only the bot owner", await self.reply(handler, 2))
            allow.assert_not_called()
            deny.assert_not_called()
