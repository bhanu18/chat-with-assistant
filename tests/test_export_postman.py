"""Export captures a prepared request without summaries, inference, or tools."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite.aio import AsyncSqliteStore

from agents.agent import build_agent
from agents.context_manager import ContextManager
from agents.history import HistoryCompactor
from agents.model_client import client
from agents.reply import checkpoint_serializer
from model import ChatContext
from scripts.export_postman import capture_request


class ExportTests(unittest.IsolatedAsyncioTestCase):
    async def test_capture_keeps_saved_summary_and_restores_overrides(self):
        effects = []

        @tool
        def get_weather() -> str:
            """Return a test observation."""
            effects.append("called")
            return "sunny"

        model = client(model="test", api_key="unused", base_url="http://localhost:1/v1",
                       use_responses_api=False, max_retries=0)
        original_generate = model._agenerate
        original_invoke = ContextManager.invoke
        current = "Check weather. " + "Required input. " * 6000
        summary = HumanMessage(content="Saved summary evidence", id="summary",
                               additional_kwargs={"lc_source": "summarization"})
        try:
            with (TemporaryDirectory() as directory,
                  patch.dict(os.environ, {"LANGSMITH_TRACING": "true"}),
                  patch.object(HistoryCompactor, "summarize", new_callable=AsyncMock) as summarize,
                  patch("httpx.AsyncClient.send", new_callable=AsyncMock, side_effect=AssertionError("Network forbidden")) as network):
                async with (AsyncSqliteSaver.from_conn_string(str(Path(directory) / "checkpoints.sqlite")) as saver,
                            AsyncSqliteStore.from_conn_string(str(Path(directory) / "memory.sqlite")) as store):
                    saver.serde = checkpoint_serializer()
                    await store.setup()
                    with capture_request(model) as captured:
                        agent = build_agent(model, [get_weather], "Export test.", api_token="unused", checkpointer=saver, store=store)
                        config = {"configurable": {"thread_id": "export"}}
                        await agent.aupdate_state(config, {
                            "messages": [HumanMessage(content="Old source", id="old"),
                                         AIMessage(content="Old answer", id="answer")],
                            "_summarization_event": {"cutoff_message_id": "current", "summary_message": summary},
                        }, as_node="model")
                        saved = await agent.aget_state(config)
                        self.assertIsNotNone(saved.values.get("_summarization_event"))
                        with self.assertRaisesRegex(RuntimeError, "Request captured"):
                            await agent.ainvoke({
                                "messages": [HumanMessage(content=current, id="current")],
                            }, config=config,
                                context=ChatContext(chat_id=1, timezone="Asia/Bangkok"))
                    self.assertEqual(captured["messages"][-1]["content"], current)
                    contents = [item["content"] for item in captured["messages"][1:-1]]
                    self.assertIn("Saved summary evidence", contents)
                    self.assertNotIn("Old source", contents)
                    json.dumps(captured)  # The exported request must be JSON serializable.
                    names = {item["function"]["name"] for item in captured["tools"]}
                    self.assertTrue({"get_weather", "TelegramReply", "discover_tools"} <= names)
                    self.assertEqual(captured.get("max_tokens", captured.get("max_completion_tokens")), 4096)
                    self.assertEqual(effects, [])
                    summarize.assert_not_called()
                    network.assert_not_called()
                    self.assertIs(ContextManager.invoke, original_invoke)
                    self.assertEqual(model._agenerate, original_generate)
                    self.assertEqual(os.environ["LANGSMITH_TRACING"], "true")
        finally:
            await model.root_async_client.close()
            model.root_client.close()
