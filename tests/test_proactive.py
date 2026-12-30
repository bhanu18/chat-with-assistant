import json
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite.aio import AsyncSqliteStore

from agents.agent import build_agent, complete_chat
from agents.proactive import evaluate, parse_decision, run_background, save_suggestion, thread
from agents.reply import checkpoint_serializer
from configs.proactive import ProactiveConfig
from jobs.proactive import delivery_fields
from telegram_helpers import proactive as bot
from tests.test_memory import RecordingChat, _CALLS
from tools.profile import write_profile


SUGGESTION = {"should_send": True, "topic": "index", "message": "Try an index?"}
POLICY = ProactiveConfig(enabled=True, trigger_probability=1, active_start="00:00", active_end="00:00")
STATE = {"activity": "100"}


class SchedulingTests(unittest.TestCase):
    def test_default_off_and_no_contact_before_activity(self):
        self.assertFalse(ProactiveConfig().ready(STATE, 10000))
        self.assertFalse(POLICY.ready({}, 10000))
        self.assertFalse(POLICY.ready(STATE, 7299))
        self.assertTrue(POLICY.ready(STATE, 7300))

    def test_zone_overnight_and_daily_reset(self):
        now = datetime.fromisoformat("2026-12-27T16:00:00+00:00").timestamp()
        day = ProactiveConfig(enabled=True)
        self.assertTrue(day.eligible(STATE, now, "UTC"))
        self.assertFalse(day.eligible(STATE, now, "Asia/Bangkok"))
        night = ProactiveConfig(enabled=True, active_start="22:00", active_end="06:00")
        self.assertTrue(night.eligible(STATE, now, "Asia/Bangkok"))
        capped = dict(STATE, day="2026-12-27", count="2")
        self.assertFalse(POLICY.eligible(capped, now, "Asia/Bangkok"))
        self.assertTrue(POLICY.eligible(capped, now + 3600, "Asia/Bangkok"))

    def test_unanswered_cooldown_and_history(self):
        state = dict(STATE, **delivery_fields(STATE, dict(SUGGESTION, zone="UTC"), 10000))
        self.assertEqual(json.loads(state["recent"]), [["index", "Try an index?"]])
        self.assertFalse(POLICY.ready(state, 10000 + 6 * 3600))
        self.assertTrue(POLICY.ready(state, 10000 + 12 * 3600))
        state["activity"] = "11000"
        self.assertTrue(POLICY.ready(state, 10000 + 6 * 3600))

    def test_silence_invalid_partial_and_duplicate(self):
        for raw in ("bad", '{"should_send":false}', '{"should_send":true}',
                    json.dumps(dict(SUGGESTION, should_send="true"))):
            self.assertIsNone(parse_decision(AIMessage(content=raw), []))
        msg = AIMessage(content=json.dumps(SUGGESTION))
        self.assertIsNone(parse_decision(msg, [["Index", "other"]]))
        self.assertIsNone(parse_decision(msg, [["other", "Try an index?"]]))
        msg.response_metadata["finish_reason"] = "length"
        self.assertIsNone(parse_decision(msg, []))


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.api = AsyncMock()
        self.enterContext(patch.object(bot.allowlist, "OWNER_IDS", {1}))
        self.enterContext(patch.object(bot, "BUSY_CHATS", set()))
        self.enterContext(patch.object(bot, "remember"))
        self.idle = self.enterContext(patch.object(bot, "worker_idle", return_value=True))
        self.state = self.enterContext(patch.object(bot, "state_for", return_value=STATE))
        self.record = self.enterContext(patch.object(bot, "record_delivery"))
        self.submit = self.enterContext(patch.object(bot, "submit_run", return_value="abc"))
        self.wait = self.enterContext(patch.object(bot, "wait_for_run", return_value={
            "status": "done", "answer": json.dumps(dict(SUGGESTION, zone="UTC"))}))

    async def test_activity_only_private_owner(self):
        context = SimpleNamespace(bot_data={"proactive": POLICY})
        with patch.object(bot, "note_activity") as note:
            for uid, kind in [(1, "group"), (2, "private"), (1, "private")]:
                update = SimpleNamespace(effective_user=SimpleNamespace(id=uid),
                                         effective_chat=SimpleNamespace(id=uid, type=kind))
                await bot.track_activity(update, context)
            note.assert_awaited_once()
            self.assertEqual(note.await_args.args[0], 1)

    async def test_busy_probability_and_access(self):
        await bot.check_user(self.api, 2, POLICY)
        await bot.check_user(self.api, 1, ProactiveConfig(enabled=True, trigger_probability=0))
        self.idle.return_value = False
        await bot.check_user(self.api, 1, POLICY)
        self.submit.assert_not_awaited()

    async def test_stale_or_silent_never_delivered(self):
        self.state.side_effect = [STATE, {"activity": "101"}, STATE]
        await bot.check_user(self.api, 1, POLICY)
        self.wait.return_value = {"status": "done", "answer": ""}
        await bot.check_user(self.api, 1, POLICY)
        self.api.send_message.assert_not_awaited()
        self.record.assert_not_awaited()

    async def test_delivery_and_ack(self):
        await bot.check_user(self.api, 1, POLICY)
        self.api.send_message.assert_awaited_once_with(chat_id=1, text="Try an index?",
                                                       disable_web_page_preview=True)
        self.record.assert_awaited_once()
        self.assertEqual([call.kwargs["job_type"] for call in self.submit.await_args_list],
                         ["proactive", "delivered"])

    async def test_failed_delivery_never_acknowledged(self):
        self.api.send_message.side_effect = RuntimeError()
        with self.assertRaises(RuntimeError):
            await bot.check_user(self.api, 1, POLICY)
        self.record.assert_not_awaited()
        self.submit.assert_awaited_once()


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_foreground_preempts_evaluation(self):
        job = {"job_type": "proactive", "private": True, "chat_id": 1, "user_id": 1, "content": "100"}
        config = {"proactive": POLICY, "owner_ids": {1}}
        with (patch("agents.proactive.chat_waiting", return_value=True),
              patch("agents.proactive.evaluate") as model):
            result = await run_background("abc", job, config, None, None, None)
            self.assertEqual(result, "")
            model.assert_not_awaited()

    async def test_real_checkpoint_and_followup(self):
        async with (AsyncSqliteSaver.from_conn_string(":memory:") as saver,
                    AsyncSqliteStore.from_conn_string(":memory:") as store):
            saver.serde = checkpoint_serializer()
            await store.setup()
            agent = build_agent(RecordingChat(), [], "Test", api_token="unused",
                                checkpointer=saver, store=store)
            await complete_chat("Other private thread", 2, 2, True)
            await complete_chat("My query is slow", 1, 1, True)
            await write_profile(store, 1, {"timezone": "Europe/London"})
            before = await agent.aget_state(thread(1))
            client = AsyncMock()
            client.ainvoke.return_value = AIMessage(content=json.dumps(SUGGESTION))
            with patch("agents.proactive.state_for", return_value=STATE):
                answer = json.loads(await evaluate(agent, client, store, POLICY, 1, "100"))
            self.assertEqual(answer["zone"], "Europe/London")
            request = client.ainvoke.await_args.args[0][1][1]
            self.assertIn("My query is slow", request)
            self.assertNotIn("Other private thread", request)
            self.assertEqual(client.ainvoke.await_args.kwargs, {"max_tokens": 512})
            self.assertEqual(before.config, (await agent.aget_state(thread(1))).config)
            for _ in range(2):
                await save_suggestion(agent, 1, dict(answer, id="abc"))
            after = await agent.aget_state(thread(1))
            self.assertFalse(after.next)
            self.assertEqual(len(after.values["messages"]), len(before.values["messages"]) + 1)
            self.assertIsInstance(after.values["messages"][-1], AIMessage)
            _CALLS.clear()
            await complete_chat("Yes, how?", 1, 1, True)
            self.assertTrue(any(m.content == "Try an index?" for m in _CALLS[-1]))
