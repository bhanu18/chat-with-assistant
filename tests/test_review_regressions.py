"""Regression coverage for retry, history and pagination review findings."""
import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite.aio import AsyncSqliteStore

from agents.agent import build_agent, complete_chat
from agents.history import HistoryCompactor
from agents.model_client import sanitize_tool_history
from agents.reply import checkpoint_serializer
from agents.token_budget import ContextBudgetError, estimate
from agents.tool_results import ToolResultProcessor
from configs.context import ContextConfig
from logger.tool_log import log_call
from model.retries import TurnMetrics, active_metrics
from tests.test_context_management import ScriptedChat, call, reply
from tools.code import async_run_code, configure_sandbox
from tools.common import json_tool


class ReviewTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.history = HistoryCompactor(ContextConfig())
        self.metrics = TurnMetrics(time.monotonic(), time.monotonic() + 1800)
        self.addCleanup(active_metrics.reset, active_metrics.set(self.metrics))

    async def test_invalid_batch_is_accounted_before_validation(self):
        model = ScriptedChat()
        with TemporaryDirectory() as directory, patch("logger.tool_log._PATH", Path(directory)/"calls") as path:
            configure_sandbox(Path(directory))
            async with (AsyncSqliteSaver.from_conn_string(":memory:") as saver,
                        AsyncSqliteStore.from_conn_string(":memory:") as store):
                saver.serde = checkpoint_serializer()
                await store.setup()
                graph = build_agent(model, [log_call(json_tool(async_run_code))], "Test.",
                                    api_token="unused", checkpointer=saver, store=store)
                args = [{}, {}, {"code": 3}, {"code": " "}, {"code": "42"}]
                model._steps = [AIMessage(content="", tool_calls=[
                    {"id": str(i), "name": "run_code", "args": a} for i, a in enumerate(args)]), reply()]
                with patch("tools.code._execute", new_callable=AsyncMock, return_value={"ok": True}) as execute:
                    await complete_chat("calculate", 45)
                    execute.assert_not_awaited()
                self.assertEqual(model._schemas[-1], ["TelegramReply"])
                state = await graph.aget_state({"configurable": {"thread_id": "45"}})
                results = {m.tool_call_id: json.loads(m.content) for m in state.values["messages"]
                           if isinstance(m, ToolMessage) and m.name == "run_code"}
                self.assertEqual(list(results), ["0", "1", "2", "3", "4"])
                self.assertEqual(results["1"]["attempt_kind"], "duplicate")
                self.assertEqual(results["4"]["category"], "retry_limit")
                rows = [json.loads(row) for row in path.read_text().splitlines()]
                self.assertEqual(sorted(r["attempt"] for r in rows), [1, 2, 3, 4, 5])
                self.assertFalse(any(r["ok"] for r in rows))
                model._steps = [call("run_code", {"code": None}, "null"),
                                call("run_code", {"code": "2+2"}, "fixed"), reply()]
                await complete_chat("calculate again", 45)
                last = json.loads(path.read_text().splitlines()[-1])
                self.assertEqual(last["attempt_kind"], "correction")
                self.assertTrue(last["ok"])

    async def test_no_summary_of_summary(self):
        summary = HumanMessage(content="old", additional_kwargs={"lc_source": "summarization"})
        current = HumanMessage(content="current", id="new")
        model = AsyncMock()
        for aggressive in (False, True):
            messages = [summary, current]
            kept, event = await self.history.compact(messages, [current], model, aggressive=aggressive)
            self.assertEqual(kept, messages)
            self.assertIsNone(event)
        model.ainvoke.assert_not_awaited()
        self.assertEqual(self.metrics.redundant_summaries_skipped, 2)
        old = HumanMessage(content="more", id="old")
        with patch.object(self.history, "summarize", AsyncMock(return_value="combined")) as summarize:
            _, event = await self.history.compact([summary, old, current], [old, current], model, aggressive=True)
            self.assertEqual(summarize.await_args.args[0], [summary, old])
            self.assertEqual(event["cutoff_message_id"], "new")

    def test_reused_id_does_not_complete_active_call(self):
        old = call("run_code", {"code":"1"}, "same")
        msgs = [old, ToolMessage(content="1", tool_call_id="same"),
                HumanMessage(content="next"), call("run_code", {"code":"2"}, "same")]
        with self.assertRaises(ContextBudgetError):
            self.history.sanitize_historical_messages(msgs)

    def test_reused_invalid_id_and_reverse_order(self):
        bad = AIMessage(content="", invalid_tool_calls=[dict(name="run_code", args="{", id="a", error="invalid")])
        batch = AIMessage(content="", tool_calls=[dict(name="run_code", args={"code":"1"}, id=i) for i in "ab"])
        msgs = [bad, ToolMessage(content="invalid", tool_call_id="a"), HumanMessage(content="next"), batch,
                *(ToolMessage(content=i, tool_call_id=i) for i in "baa")]
        cleaned = self.history.sanitize_historical_messages(msgs)
        self.assertEqual([m.content for m in cleaned if isinstance(m, ToolMessage)], ["b", "a"])
        self.assertEqual(len(batch.tool_calls), 2)

    def test_wire_reused_ids(self):
        def assistant(args):
            return {"role":"assistant", "tool_calls":[{"id":"a","function":{"arguments":args}}]}
        def tool(text):
            return {"role":"tool", "tool_call_id":"a", "content":text}
        msgs = [assistant("{"), tool("bad"), assistant("{}"), {"role":"user","content":"next"},
                tool("orphan"), assistant("{}"), tool("good"), tool("extra")]
        result = sanitize_tool_history({"messages":msgs})["messages"]
        self.assertEqual([m["content"] for m in result if m["role"]=="tool"], ["good"])
        self.assertNotIn("tool_calls", result[1])
        with self.assertRaises(ContextBudgetError):
            sanitize_tool_history({"messages":[{"role":"user","content":"now"}, assistant("{}")]})

    @patch("agents.token_budget._encoding", return_value=None)
    def test_minimum_budget_pages(self, _):
        processor = ToolResultProcessor(ContextConfig(result_budget=256))
        source = 'ไทย "\\\n' * 20 + "🌿" * 130
        path = processor.artifact_id(source)
        files = {path: {"content": source}}
        cursor = (0, 0)
        recovered = ""
        for _ in range(len(source)):
            page = processor.retrieve_excerpt(files, path, offset=cursor[0], character_offset=cursor[1], limit=3)
            self.assertLessEqual(estimate(page), 256)
            recovered += page["excerpt"]
            if len(recovered) == len(source):
                break
            nxt = (page["next_offset"], page.get("next_character_offset", 0))
            self.assertGreater(nxt, cursor)
            cursor = nxt
        self.assertEqual(recovered, source)
        self.assertNotIn("next_offset", page)
        continued = processor.retrieve_excerpt(files, path, query="ไทย", offset=3, limit=1)
        self.assertEqual(continued["line_start"], 4)
        self.assertNotIn("next_offset", processor.retrieve_excerpt(files, path, offset=999))
        error = processor.retrieve_excerpt(files, path, token_budget=125)
        self.assertEqual(error["category"], "artifact_budget_too_small")
        self.assertNotIn("next_offset", error)
        self.assertEqual(self.metrics.artifact_budget_errors, 1)
