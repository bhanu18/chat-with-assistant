import asyncio
import json
import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite.aio import AsyncSqliteStore

from agents.agent import build_agent, complete_chat
from agents.context_manager import ContextManager
from agents.model_client import client
from agents.reply import checkpoint_serializer
from configs.context import ContextConfig
from logger.tool_log import log_call
from model.retries import TurnMetrics, active_metrics, fingerprint
from tests.test_context_management import ScriptedChat, call, reply, request
from tools.code import async_run_code, configure_sandbox
from tools.common import json_tool


class RetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        configure_sandbox(self.directory)
        self.turn = TurnMetrics(time.monotonic(), time.monotonic() + 1800)
        self.addCleanup(active_metrics.reset, active_metrics.set(self.turn))
        self.policy = self.turn.policies["run_code"]

    async def test_parallel_duplicate_and_correction(self):
        self.assertNotEqual(fingerprint("'a b'"), fingerprint("'ab'"))
        a, b, c = await asyncio.gather(*(async_run_code(code) for code in
                                        ("1 & 2", "1&2 # same\n", "1 + 2")))
        self.assertEqual(a["category"], "unsupported_operator")
        self.assertIn("BitAnd", a["error"])
        self.assertEqual(b["attempt_kind"], "duplicate")
        self.assertEqual(c["attempt_kind"], "correction")
        self.assertEqual(c["stdout"], "3")
        self.assertEqual((self.policy.failures, self.policy.duplicates, self.policy.consecutive), (1, 1, 0))
        self.assertTrue((await async_run_code("1&2"))["stop"])
        self.assertEqual((await async_run_code("3+4"))["category"], "retry_limit")

    async def test_transient_failures_are_not_cached(self):
        with patch("tools.code._execute", AsyncMock(side_effect=[
                dict(ok=False, category="timeout"), dict(ok=True, stdout="2")])) as execute:
            await async_run_code("1+1")
            self.assertTrue((await async_run_code("1+1"))["ok"])
            self.assertEqual(execute.await_count, 2)

    async def test_intermittent_failures(self):
        for i in range(5):
            result = await async_run_code(f"{i} & 2")
            if i < 4:
                self.assertFalse(result["stop"])
                self.assertTrue((await async_run_code("1+1"))["ok"])
        self.assertTrue(result["stop"])
        self.assertEqual(self.policy.consecutive, 1)

    async def test_cancellation_reaps_process(self):
        runner = self.directory / "sleep.py"
        runner.write_text("import time, pathlib\npathlib.Path('ready').touch()\ntime.sleep(30)")
        real = asyncio.create_subprocess_exec
        children = []

        async def launch(*args, **kwargs):
            child = await real(*args, **kwargs)
            children.append(child)
            return child

        with patch("tools.code._RUNNER", runner), patch("asyncio.create_subprocess_exec", launch):
            task = asyncio.create_task(async_run_code("2"))
            async with asyncio.timeout(3):
                while not (self.directory / "sandbox/ready").exists():
                    await asyncio.sleep(.01)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertIsNotNone(children[0].returncode)
            self.assertEqual(self.policy.failures, 0)

    async def test_deadline_interrupts_inference_and_bounds_final(self):
        manager = ContextManager(ContextConfig())
        self.policy.attempts = 1
        self.turn.deadline = time.monotonic() + 180.1
        cancelled = asyncio.Event()
        calls = []

        async def handler(req):
            calls.append(req)
            if len(calls) == 1:
                try:
                    await asyncio.sleep(60)
                finally:
                    cancelled.set()
            raise RuntimeError("provider unavailable")

        with patch.dict(os.environ, LLAMA_CPP_FINAL_REASONING_TOKENS="128"):
            result = await manager.invoke(request([HumanMessage(content="calculate")]), handler)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(len(calls), 2)
        self.assertIn(manager.verification, calls[0].system_message.text)
        self.assertNotIn(manager.verification, calls[-1].system_message.text)
        self.assertIn("only verified", calls[-1].system_message.text)
        self.assertEqual(calls[-1].tools, [])
        self.assertEqual(calls[-1].model_settings["max_tokens"], 768)
        self.assertEqual(calls[-1].model_settings["extra_body"]["reasoning_budget_tokens"], 128)
        self.assertTrue(self.turn.fallback)
        self.assertIn("verify", result.result[0].content)

    async def test_cancel_closes_http_inference_without_retry(self):
        received, disconnected = asyncio.Event(), asyncio.Event()

        async def stalled(reader, writer):
            try:
                header = await reader.readuntil(b"\r\n\r\n")
                size = next(int(line.split(b":")[1]) for line in header.lower().splitlines()
                            if line.startswith(b"content-length:"))
                await reader.readexactly(size)
                received.set()
                if await reader.read(1) == b"":
                    disconnected.set()
            finally:
                writer.close()

        async with await asyncio.start_server(stalled, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            model = client(model="test", api_key="unused", base_url=f"http://127.0.0.1:{port}/v1",
                           context_config=ContextConfig(tokenizer_mode="estimate"),
                           use_responses_api=False, max_retries=0)
            self.policy.failures = 5
            self.policy.attempts = 5
            manager = ContextManager(ContextConfig())
            task = asyncio.create_task(manager.invoke(request([HumanMessage(content="calculate")]),
                                                      lambda r: model.ainvoke(r.messages)))
            try:
                async with asyncio.timeout(5):
                    await received.wait()
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    await disconnected.wait()
                self.assertEqual(self.turn.inference_calls, 1)
                self.assertFalse(self.turn.fallback)
            finally:
                task.cancel()
                await model.root_async_client.close()
                model.root_client.close()

    async def test_no_time_for_final_call(self):
        self.policy.attempts = 1
        self.turn.deadline = time.monotonic() + 4
        handler = AsyncMock()
        await ContextManager(ContextConfig()).invoke(request([HumanMessage(content="calculate")]), handler)
        handler.assert_not_awaited()
        self.assertEqual(self.turn.report()["fallback"], 1)

    async def test_log_status(self):
        path = self.directory / "calls.jsonl"
        with patch("logger.tool_log._PATH", path):
            log_call(lambda: {"ok": False})()
            await log_call(json_tool(async_run_code))("1&2")
            log_call(lambda: "success")()
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([r["ok"] for r in rows], [False, False, True])
        self.assertEqual(rows[1]["turn_id"], self.turn.turn_id)
        self.assertEqual(rows[1]["category"], "unsupported_operator")

    async def test_graph_finalization_and_checkpoint(self):
        model = ScriptedChat()
        async with (AsyncSqliteSaver.from_conn_string(":memory:") as saver,
                    AsyncSqliteStore.from_conn_string(":memory:") as store):
            saver.serde = checkpoint_serializer()
            await store.setup()
            agent = build_agent(model, [json_tool(async_run_code)], "Test assistant.",
                                api_token="unused", checkpointer=saver, store=store)
            for chat, final in ((10, reply()), (11, call("run_code", {"code": "5"}, "forbidden"))):
                batch = AIMessage(content="", tool_calls=[
                    {"id": str(i), "name": "run_code", "args": {"code": code}} for i, code in
                    enumerate(["from math import sqrt", "x.append(1)", "sum=1", "4+4"])])
                model._steps = [batch, final]
                answer = await complete_chat("Calculate with run_code", chat)
                self.assertEqual(model._schemas[-1], ["TelegramReply"])
                self.assertIn("Do not restart", str(model._calls[-1][0].content))
                if chat == 10:
                    self.assertEqual(answer, "done")
                else:
                    self.assertIn("couldn't verify", answer)
                saved = await agent.aget_state({"configurable": {"thread_id": str(chat)}})
                results = [m for m in saved.values["messages"] if isinstance(m, ToolMessage) and m.name == "run_code"]
                self.assertEqual([m.tool_call_id for m in results], ["0", "1", "2", "3"])
                self.assertEqual(json.loads(results[-1].content)["category"], "retry_limit")
                model._steps = [call("run_code", {"code": "4+4"}, "next"), reply()]
                self.assertEqual(await complete_chat("Calculate 4+4", chat), "done")
                self.assertIn("run_code", model._schemas[-1])
