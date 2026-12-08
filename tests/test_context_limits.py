"""Oversized built-in tool results must not consume the model's answer space."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite.aio import AsyncSqliteStore

from agents.agent import (
    LlamaCppError, MAX_TOOL_RESULT_CHARS, _LocalSummarizationMiddleware,
    _final_text, build_agent, local_token_count, prepare_model_state,
)
from agents.reply import TelegramReply, checkpoint_serializer
from model import ChatContext
from tests.test_memory import RecordingChat, _CALLS


class ContextLimitTests(unittest.TestCase):
    def test_offload_preserves_result_and_tool_identity(self):
        body = "history line\n" * 6000
        original = ToolMessage(content=body, name="read_file", tool_call_id="read-1", id="result-1")
        update = prepare_model_state({"messages": [original]})
        preview = update["messages"][-1]
        self.assertEqual(preview.id, original.id)
        self.assertEqual(preview.tool_call_id, original.tool_call_id)
        self.assertLess(len(preview.content), MAX_TOOL_RESULT_CHARS)
        self.assertIn("read_file", preview.content)
        file = next(iter(update["files"].values()))
        self.assertEqual(file["content"], body)
        self.assertEqual(original.content, body)
        self.assertIsNone(prepare_model_state({"messages": [preview], "files": update["files"]}))

    def test_small_results_are_unchanged(self):
        message = ToolMessage(content="ok", tool_call_id="1")
        self.assertIsNone(prepare_model_state({"messages": [message]}))

    def test_reasoning_and_answer_reservation(self):
        plain = AIMessage(content="")
        thinking = AIMessage(content="", additional_kwargs={"reasoning_content": "x" * 1000})
        self.assertGreaterEqual(local_token_count([thinking]) - local_token_count([plain]), 400)
        middleware = _LocalSummarizationMiddleware(RecordingChat(), context_tokens=32768)
        request = SimpleNamespace(model=SimpleNamespace(profile=None, max_tokens=4096), model_settings={})
        self.assertEqual(middleware._input_budget(request), int(32768 * .85) - 4096)
        request.model_settings = {"max_tokens": 8192}
        self.assertEqual(middleware._input_budget(request), int(32768 * .85) - 8192)

    def test_length_limited_reasoning_is_not_a_successful_answer(self):
        message = AIMessage(content="", additional_kwargs={"reasoning_content": "private reasoning"},
                            response_metadata={"finish_reason": "length", "token_usage": {
                                "prompt_tokens": 32674, "completion_tokens": 93}})
        with self.assertRaisesRegex(LlamaCppError, "token limit"):
            _final_text({"messages": [message]})
        with self.assertRaisesRegex(LlamaCppError, "no answer"):
            _final_text({"structured_response": TelegramReply(blocks=[]), "messages": []})
        self.assertEqual(_final_text({"messages": [AIMessage(content="answer")]}), "answer")


class ContextGraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_builtin_read_result_is_capped_before_any_model_call(self):
        _CALLS.clear()
        with TemporaryDirectory() as d:
            root = Path(d)
            async with (
                AsyncSqliteSaver.from_conn_string(str(root / "checkpoints.sqlite")) as saver,
                AsyncSqliteStore.from_conn_string(str(root / "memory.sqlite")) as store,
            ):
                saver.serde = checkpoint_serializer()
                await store.setup()
                agent = build_agent(RecordingChat(), [], "Test assistant.", api_token="unused",
                                    checkpointer=saver, store=store)
                body = "Archived conversation details.\n" * 2500
                config = {"configurable": {"thread_id": "large-read"}}
                result = await agent.ainvoke({"messages": [
                    HumanMessage(content="Find the relevant history."),
                    AIMessage(content="", tool_calls=[{"name": "read_file", "args": {
                        "file_path": "/conversation_history/test.md", "limit": 200}, "id": "read-1"}]),
                    ToolMessage(content=body, name="read_file", tool_call_id="read-1"),
                ]}, config=config, context=ChatContext(chat_id=1, timezone="Asia/Bangkok"))
                self.assertEqual(_final_text(result), "ok")
                self.assertTrue(_CALLS)
                for messages in _CALLS:
                    for message in messages:
                        if isinstance(message, ToolMessage):
                            self.assertLessEqual(len(str(message.content)), MAX_TOOL_RESULT_CHARS)
                saved = await agent.aget_state(config)
                files = saved.values["files"]
                self.assertTrue(any(v.get("content") == body for v in files.values()))
