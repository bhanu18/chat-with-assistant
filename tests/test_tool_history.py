"""Truncated tool calls must not poison later model requests."""

import json
import unittest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agents.history import HistoryCompactor
from configs.context import ContextConfig
from agents.model_client import INVALID_TOOL_NOTE, client, sanitize_tool_history


class ToolHistoryTests(unittest.TestCase):
    def test_request_repair_preserves_valid_calls_and_original_history(self):
        original = AIMessage(
            id="assistant-1", content="draft", additional_kwargs={"reasoning_content": "reasoning"},
            tool_calls=[{"name": "read_file", "args": {"file_path": "/ok"}, "id": "good"}],
            invalid_tool_calls=[{"name": "read_file", "args": "{", "id": "bad", "error": "bad JSON"}],
        )
        state = {"messages": [original, ToolMessage(content="ok", tool_call_id="good"),
                              ToolMessage(content="failed", tool_call_id="bad")]}
        history = HistoryCompactor(ContextConfig())
        prepared = history.sanitize_historical_messages(state["messages"])
        repaired = prepared[0]
        self.assertEqual(repaired.id, original.id)
        self.assertEqual(repaired.tool_calls, original.tool_calls)
        self.assertEqual(repaired.additional_kwargs["reasoning_content"], "reasoning")
        self.assertEqual(repaired.invalid_tool_calls, [])
        self.assertIn("Invalid earlier tool arguments", repaired.content)
        self.assertEqual(prepared[-1].tool_call_id, "good")
        self.assertTrue(original.invalid_tool_calls)
        self.assertEqual(history.sanitize_historical_messages(prepared), prepared)

    def test_actual_client_serialization_omits_unclosed_json(self):
        model = client(model="test", api_key="unused", base_url="http://127.0.0.1:8080/v1", use_responses_api=False)
        broken = AIMessage(content="", additional_kwargs={"reasoning_content": "thought"},
                           invalid_tool_calls=[{"name": "read_file", "args": "{", "id": "bad", "error": "invalid"}])
        payload = model._get_request_payload([broken, HumanMessage(content="try again")])
        self.assertNotIn("tool_calls", payload["messages"][0])
        self.assertEqual(payload["messages"][0]["reasoning_content"], "thought")
        self.assertIn(INVALID_TOOL_NOTE, payload["messages"][0]["content"])

    def test_valid_json_arguments_are_not_rewritten(self):
        args = json.dumps({"file_path": "/file", "limit": 10})
        payload = {"messages": [{"role": "assistant", "content": None, "tool_calls": [
            {"id": "good", "function": {"name": "read_file", "arguments": args}}]},
            {"role": "tool", "tool_call_id": "good", "content": "result"}]}
        self.assertEqual(sanitize_tool_history(payload)["messages"][0]["tool_calls"][0]["function"]["arguments"], args)
        self.assertEqual(len(payload["messages"]), 2)

    def test_raw_mixed_calls_remove_only_invalid_call_and_its_result(self):
        payload = {"messages": [{"role": "assistant", "content": None, "tool_calls": [
            {"id": "bad", "function": {"name": "read_file", "arguments": "{"}},
            {"id": "good", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "bad", "content": "failed"},
            {"role": "tool", "tool_call_id": "good", "content": "ok"}]}
        cleaned = sanitize_tool_history(payload)
        self.assertEqual(len(cleaned["messages"]), 2)
        self.assertEqual([c["id"] for c in cleaned["messages"][0]["tool_calls"]], ["good"])
        self.assertEqual(cleaned["messages"][-1]["tool_call_id"], "good")
