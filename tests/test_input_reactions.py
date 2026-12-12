import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from telegram.error import BadRequest, NetworkError

from telegram_helpers import media, replies


class ReplyTests(unittest.IsolatedAsyncioTestCase):
    async def test_reaction_log_redacts_credentials_and_reports_transport_cause(self):
        error = NetworkError("Connection reset\nhttps://example.org/bot123456:fake/send "
                             "fake-telegram-token fake-model-token 123456:standalone")
        error.__cause__ = ConnectionResetError()
        message = SimpleNamespace(message_id=149, text="private message", caption=None,
                                  set_reaction=AsyncMock(side_effect=error))
        with patch.dict(os.environ, TELEGRAM_BOT_TOKEN="fake-telegram-token", LM_API_TOKEN="fake-model-token"), \
                self.assertLogs(replies.logger, level="WARNING") as logs:
            await replies.react_to_input(message)
        line, = logs.output
        self.assertIn("149 emoji=👍 error=NetworkError cause=ConnectionResetError reason=Connection reset", line)
        for secret in ("private message", "fake", "example.org", "standalone", "\n"):
            self.assertNotIn(secret, line)
        message.set_reaction.assert_awaited_once()

    async def test_reaction_failure_still_sends_one_final_reply(self):
        message = SimpleNamespace(
            message_id=3, text="How does this work?", caption=None,
            set_reaction=AsyncMock(side_effect=BadRequest("reactions disabled")),
            reply_text=AsyncMock(return_value=SimpleNamespace(message_id=4)),
        )
        update = SimpleNamespace(effective_message=message,
                                 effective_chat=SimpleNamespace(id=12, type="private"),
                                 effective_user=SimpleNamespace(id=13))

        async def finished(*args):
            message.reply_text.assert_not_awaited()
            self.assertIn(12, replies.BUSY_CHATS)
            return {"status": "done", "answer": "The answer"}

        with patch.object(replies, "remember"), patch.object(replies, "message_label", return_value=message.text), patch.object(replies, "submit_run", new=AsyncMock(return_value="run")), patch.object(replies, "wait_for_run", side_effect=finished):
            await replies.stream_reply(update, SimpleNamespace(), message.text)
        message.set_reaction.assert_awaited_once_with("🤔")
        message.reply_text.assert_awaited_once_with("The answer")
        self.assertNotIn(12, replies.BUSY_CHATS)

    async def test_empty_audio_has_no_loading_message_and_releases_chat(self):
        message = SimpleNamespace(message_id=3, text=None, caption=None, voice=True,
                                  set_reaction=AsyncMock(), reply_text=AsyncMock())
        update = SimpleNamespace(effective_message=message, effective_chat=SimpleNamespace(id=12))
        with patch.object(media, "transcribe_voice", return_value=""):
            await media.answer_speech(update, SimpleNamespace(), b"audio", "voice", "")
        message.set_reaction.assert_awaited_once_with("👀")
        message.reply_text.assert_awaited_once_with("I couldn't hear any words in that audio.")
        self.assertNotIn(12, replies.BUSY_CHATS)
