"""Request budgets, lossless history, discovery, and isolated artifact retrieval."""

import asyncio
import copy
import hashlib
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from langchain.agents.middleware import ModelRequest
from langchain.agents.middleware.types import ModelResponse
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite.aio import AsyncSqliteStore
from pydantic import PrivateAttr

from agents.agent import build_agent, _final_text
from agents.context_manager import ContextManager
from agents.history import HistoryCompactor
from agents.model_client import client
from agents.reply import TelegramReply, checkpoint_serializer
from agents.token_budget import ContextBudgetError, TokenCount, TokenCounter, clip, dump, estimate
from agents import token_budget
from agents.tool_results import ToolResultProcessor, file_text
from agents.tool_selector import ToolSelector, tool_name
from configs.context import ContextConfig
from model import ChatContext


def definition(name):
    return {"type": "function", "function": {"name": name, "description": name,
            "parameters": {"type": "object", "properties": {}}}}


class ScriptedChat(BaseChatModel):
    _steps: list = PrivateAttr(default_factory=list)
    _calls: list = PrivateAttr(default_factory=list)
    _schemas: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self):
        return "scripted"

    def _get_ls_params(self, **kwargs):
        return {"ls_provider": "openai", "ls_model_name": "scripted"}

    def bind_tools(self, tools, **kwargs):
        self._schemas.append([tool_name(t) for t in tools])
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._calls.append(copy.deepcopy(messages))
        if messages and messages[0].type == "system" and str(messages[0].content).startswith("Summarize conversation DATA"):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="invalid summary"))])
        answer = self._steps.pop(0) if self._steps else reply()
        if isinstance(answer, Exception):
            raise answer
        return ChatResult(generations=[ChatGeneration(message=answer)])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._generate(messages, stop, run_manager, **kwargs)


def call(name, args, identifier):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": identifier}])


def reply():
    return call("TelegramReply", {"blocks": [{"text": "done"}]}, "final")


def request(messages, tools=(), policy=None, state=None):
    return ModelRequest(model=ScriptedChat(), messages=messages, system_message=SystemMessage(content="Essential rules."),
                        tools=list(tools), response_format=ToolStrategy(TelegramReply),
                        state=state or {"messages": messages}, runtime=SimpleNamespace(context=ChatContext(chat_id=1, timezone="Asia/Bangkok")))


class PolicyTests(unittest.TestCase):
    def test_verification_does_not_promote_task_budgets(self):
        selector = ToolSelector()
        for text, profile in [
            ("How many ways can I arrange five cards?", "reasoning"),
            ("Calculate 17 * 23", "reasoning"), ("Logic puzzle: who is lying?", "reasoning"),
            ("Analyze the trade-offs between the two plans", "general"),
            ("Design an algorithm for the shortest path", "general"),
            ("Check the time complexity of this Python function", "coding"),
            ("Find a schedule satisfying these constraints", "general"),
            ("คำนวณ 7 × 8", "reasoning"),
        ]:
            with self.subTest(text=text):
                self.assertTrue(selector.needs_verification(text))
                self.assertEqual(selector.task_type(text), profile)
        for text in ("Thanks", "Weather on 2026-12-12", "Remind me about math class",
                     "Translate this puzzle into Thai", "https://example.com/analysis", "Show my reminders"):
            self.assertFalse(selector.needs_verification(text), text)

    def test_defaults_and_reservations(self):
        policy = ContextConfig().validate()
        self.assertEqual(policy.prompt_budget(4096), 23552)
        self.assertEqual(policy.prompt_budget(10000), 21744)
        with self.assertRaises(ValueError):
            replace(policy, context_tokens=4096).validate()
        with self.assertRaises(ValueError):
            replace(policy, compact_pressure=.5).validate()

    def test_generation_override_precedence(self):
        with patch.dict("os.environ", {"LLAMA_CPP_MAX_TOKENS": "3000", "GENERATION_REASONING_MAX_TOKENS": "7000"}, clear=True):
            config = ContextConfig.from_env()
        self.assertEqual(config.profiles["general"].max_tokens, 3000)
        self.assertEqual(config.profiles["reasoning"].max_tokens, 7000)

    def test_selection_and_discovery(self):
        selector = ToolSelector()
        tools = [definition(n) for n in ("get_weather", "get_exchange_rate", "run_code", "set_reminder", "cancel_reminder",
                                        "web_search", "firecrawl_crawl", "read_file", "discover_tools", "get_current_time")]
        def names(text):
            return {tool_name(t) for t in selector.select_tools(text, [HumanMessage(content=text)], tools, 2000)}
        self.assertIn("get_weather", names("อากาศวันนี้"))
        self.assertIn("set_reminder", names("remind me tomorrow"))
        self.assertIn("get_current_time", names("what time is it"))
        self.assertNotIn("firecrawl_crawl", names("solve this ferryman riddle"))
        self.assertTrue({"get_weather", "set_reminder"} <= names("check weather and remind me tomorrow"))
        self.assertIn("firecrawl_crawl", selector.discover_tools("firecrawl_crawl", tools))
        self.assertEqual(selector.discover_tools("execute", []), [])


class ResultTests(unittest.TestCase):
    def setUp(self):
        self.processor = ToolResultProcessor(ContextConfig())

    def test_offload_preserves_full_result_and_ids(self):
        raw = "https://example.test/source\n" + "exact evidence\n" * 3000
        message = ToolMessage(content=raw, name="web_search", tool_call_id="search", id="message")
        files = self.processor.artifacts([message], {})
        prepared = self.processor.process([message], files)[0]
        self.assertLessEqual(estimate(prepared.content), 1500)
        self.assertEqual(message.content, raw)
        self.assertEqual(prepared.id, message.id)
        data = json.loads(prepared.content)
        self.assertIn("https://example.test/source", data["excerpt"])
        self.assertEqual(file_text(files[data["artifact_id"]]), raw)
        self.assertIn("error", self.processor.retrieve_excerpt({}, data["artifact_id"]))

    def test_exact_long_line_can_be_recovered_in_pages(self):
        raw = "print('exact \\ code \"')" * 2000
        message = ToolMessage(content=raw, tool_call_id="code")
        files = self.processor.artifacts([message], {})
        path = self.processor.artifact_id(raw)
        recovered = ""
        character_offset = 0
        for _ in range(200):
            page = self.processor.retrieve_excerpt(files, path, character_offset=character_offset)
            response = ToolMessage(content=dump(page), name="retrieve_tool_result", tool_call_id="retrieval")
            processed = self.processor.process([HumanMessage(content="Recover exact code"), response], files)[-1]
            self.assertEqual(json.loads(processed.content), page)
            page = json.loads(processed.content)
            recovered += page["excerpt"]
            self.assertLessEqual(estimate(page), 3000)
            if "next_character_offset" not in page:
                break
            self.assertGreater(page["next_character_offset"], character_offset)
            character_offset = page["next_character_offset"]
        self.assertEqual(recovered, raw)

    def test_requested_query_and_offset_survive_result_processing(self):
        raw = "".join(f"line {i}: filler text\n" for i in range(2000)) + "UNIQUE_END_EVIDENCE\n"
        source = ToolMessage(content=raw, name="read_file", tool_call_id="source")
        files = self.processor.artifacts([source], {})
        path = self.processor.artifact_id(raw)
        for arguments in ({"query": "UNIQUE_END_EVIDENCE"}, {"offset": 2000}):
            with self.subTest(arguments=arguments):
                page = self.processor.retrieve_excerpt(files, path, **arguments)
                response = ToolMessage(content=dump(page), name="retrieve_tool_result", tool_call_id="retrieval", id="message")
                processed = self.processor.process([HumanMessage(content="Find the evidence"), source, response], files)[-1]
                self.assertEqual(json.loads(processed.content), page)
                self.assertIn("UNIQUE_END_EVIDENCE", processed.content)
                self.assertEqual(processed.id, response.id)
                self.assertEqual(processed.tool_call_id, response.tool_call_id)

    def test_internal_preview_can_be_rebudgeted_without_nesting(self):
        raw = "Original evidence. " * 3000
        source = ToolMessage(content=raw, name="read_file", tool_call_id="source")
        files = self.processor.artifacts([source], {})
        preview = self.processor.process([source], files)
        reduced = self.processor.process(preview, files, aggregate=700)[0]
        data = json.loads(reduced.content)
        self.assertEqual(data["artifact_id"], self.processor.artifact_id(raw))
        self.assertTrue(raw.startswith(data["excerpt"]))
        self.assertLessEqual(estimate(reduced.content), 700)

    def test_dedup_retains_two_tool_response_ids(self):
        messages = [ToolMessage(content="same", tool_call_id="a"), ToolMessage(content="same", tool_call_id="b")]
        processed = self.processor.process(messages, {})
        self.assertEqual([m.tool_call_id for m in processed], ["a", "b"])
        self.assertIn("duplicate_of_tool_call", processed[0].content)

    def test_aggregate_budget_offloads_individually_small_results(self):
        messages = [HumanMessage(content="Compare these observations")]
        messages.extend(ToolMessage(content=f"observation-{i}: " + "value " * 300, tool_call_id=str(i)) for i in range(12))
        files = self.processor.artifacts(messages, {})
        processed = self.processor.process(messages, files)
        self.assertLessEqual(sum(estimate(m.content) for m in processed if isinstance(m, ToolMessage)), 8000)
        self.assertTrue(files)

    def test_search_normalization_keeps_dates_urls_and_full_source(self):
        row = {"title": "Observation", "url": "https://example.test/one", "date": "2026-12-01", "snippet": "Evidence"}
        body = json.dumps({"source": "search", "results": [row, row]})
        message = ToolMessage(content=body, name="web_search", tool_call_id="search")
        files = self.processor.artifacts([message], {})
        result = json.loads(self.processor.process([message], files)[0].content)
        self.assertEqual(result["data"]["results"], [row])
        self.assertEqual(file_text(files[result["artifact_id"]]), body)


class LocalTokenizerTests(unittest.TestCase):
    def setUp(self):
        token_budget._encoding.cache_clear()
        self.addCleanup(token_budget._encoding.cache_clear)

    def test_missing_disabled_and_corrupt_cache_do_not_load_tokenizer(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / hashlib.sha1(token_budget._ENCODING_URL.encode()).hexdigest()
            for kind in ("missing", "disabled", "corrupt"):
                with self.subTest(kind=kind):
                    token_budget._encoding.cache_clear()
                    if kind == "corrupt":
                        path.write_bytes(b"invalid tokenizer cache")
                    with (patch.dict(os.environ, {"TIKTOKEN_CACHE_DIR": "" if kind == "disabled" else directory}),
                          patch.object(token_budget.tiktoken, "get_encoding") as load):
                        self.assertEqual(estimate("hello"), 5)
                        self.assertEqual(clip("hello" * 100, 12), "hellohellohe")
                        load.assert_not_called()

    def test_initialization_failure_is_cached_across_estimates_and_clipping(self):
        with (patch.object(token_budget, "_cached_encoding_available", return_value=True),
              patch.object(token_budget.tiktoken, "get_encoding", side_effect=OSError("unavailable")) as load):
            self.assertLessEqual(estimate(clip("some text " * 200, 64)), 64)
            self.assertEqual(estimate("hello"), 5)
            load.assert_called_once_with("cl100k_base")

    def test_valid_cached_tokenizer_is_used_once(self):
        data = b"test cached tokenizer"
        with TemporaryDirectory() as directory:
            path = Path(directory) / hashlib.sha1(token_budget._ENCODING_URL.encode()).hexdigest()
            path.write_bytes(data)
            encoding = SimpleNamespace(encode=lambda text, **kwargs: [1])
            with (patch.dict(os.environ, {"TIKTOKEN_CACHE_DIR": directory}),
                  patch.object(token_budget, "_ENCODING_SHA256", hashlib.sha256(data).hexdigest()),
                  patch.object(token_budget.tiktoken, "get_encoding", return_value=encoding) as load):
                self.assertEqual(estimate("hello"), 3)
                self.assertEqual(estimate("hello again"), 6)
                load.assert_called_once_with("cl100k_base")


class ContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_verification_uses_caption_only_for_media(self):
        manager = ContextManager(ContextConfig())
        media = {"type": "image_url", "image_url": {"url": "data:image/png;base64,9+9="}}
        for caption, expected in [("Describe this photo", False), ("Solve the equation shown", True)]:
            message = HumanMessage(content=[{"type": "text", "text": caption}, media])
            prepared = manager.prepare(request([message]))
            self.assertEqual(manager.verification in prepared.system_message.text, expected)

    async def test_inline_verification_counts_toward_prompt_limit(self):
        manager = ContextManager(ContextConfig(tokenizer_mode="estimate"))
        req = request([HumanMessage(content="Analyze the trade-offs")])
        prepared, _, diag = await manager.build_context(req)
        self.assertEqual(prepared.model_settings["max_tokens"], 4096)
        self.assertNotIn("extra_body", prepared.model_settings)
        self.assertIn(manager.verification, prepared.system_message.text)
        without = prepared.override(system_message=req.system_message)
        base = await manager.counter.count(manager.payload(without))
        self.assertGreater(diag["prompt_tokens"], base.tokens)
        self.assertEqual(diag["prompt_tokens"], (await manager.counter.count(manager.payload(prepared))).tokens)
        limited = ContextManager(replace(manager.config, context_tokens=8192+1024+base.tokens))
        with self.assertRaises(ContextBudgetError):
            await limited.build_context(req)
        self.assertEqual(req.system_message.text, "Essential rules.")

    async def test_history_search_includes_structured_answers_and_is_scoped(self):
        history = HistoryCompactor(ContextConfig())
        answer = call("TelegramReply", {"blocks": [{"text": "The reference is amber-742."}]}, "answer")
        answer.id = "answer-message"
        state = {"messages": [HumanMessage(content="Earlier question"), answer, HumanMessage(content="Recall the reference")]}
        found = history.retrieve_relevant_history(state, "amber-742")
        self.assertIn("amber-742", json.dumps(found))
        self.assertEqual(history.retrieve_relevant_history({"messages": []}, "amber-742")["results"], [])

    async def test_group_does_not_receive_profile_update_schema(self):
        manager = ContextManager(ContextConfig())
        prepared = manager.prepare(request([HumanMessage(content="update my profile")], [definition("update_profile")]))
        self.assertNotIn("update_profile", [tool_name(t) for t in prepared.tools])

    async def test_reasoning_and_current_sequence_preserved_without_mutation(self):
        history = HistoryCompactor(ContextConfig())
        old = AIMessage(content="previous", additional_kwargs={"reasoning_content": "old reasoning"})
        active = call("run_code", {"code": "2+2"}, "calc")
        active.additional_kwargs["reasoning_content"] = "active reasoning"
        messages = [HumanMessage(content="old"), old, HumanMessage(content="current"), active, ToolMessage(content="4", tool_call_id="calc")]
        result = history.sanitize_historical_messages(messages)
        self.assertNotIn("reasoning_content", result[1].additional_kwargs)
        self.assertEqual(result[3].additional_kwargs["reasoning_content"], "active reasoning")
        self.assertEqual(old.additional_kwargs["reasoning_content"], "old reasoning")
        self.assertEqual(result[-1].tool_call_id, result[-2].tool_calls[0]["id"])

    async def test_tokenizer_failure_and_server_count(self):
        counter = TokenCounter(ContextConfig(), "http://localhost:8080/v1")
        payload = {"messages": [{"role": "user", "content": "ข้อความภาษาไทย"}], "max_tokens": 4096}
        with patch("httpx.AsyncClient.post", side_effect=httpx.ConnectError("offline")):
            result = await counter.count(payload)
        self.assertEqual(result.method, "estimated")
        self.assertGreater(result.tokens, 0)
        counter.unavailable_until = 0
        responses = [httpx.Response(200, json={"prompt": "rendered with tools"}, request=httpx.Request("POST", "http://test")),
                     httpx.Response(200, json={"tokens": [1, 2, 3]}, request=httpx.Request("POST", "http://test"))]
        with patch("httpx.AsyncClient.post", side_effect=responses) as post:
            result = await counter.count(payload)
        self.assertEqual(result, TokenCount(3, "server_template"))
        self.assertEqual(post.call_args_list[0].kwargs["json"], payload)

    async def test_compaction_preserves_current_request_system_and_raw_history(self):
        messages = [HumanMessage(content="old topic " * 20000, id="old"), AIMessage(content="old answer", id="answer"),
                    HumanMessage(content="Solve this ferryman riddle.", id="current")]
        snapshot = copy.deepcopy(messages)
        manager = ContextManager(ContextConfig())
        prepared, update, diagnostics = await manager.build_context(request(messages), allow_summary=False)
        self.assertLessEqual(diagnostics["prompt_tokens"], 23552)
        self.assertTrue(prepared.system_message.text.startswith("Essential rules."))
        self.assertEqual(prepared.system_message.text.count(manager.verification), 1)
        self.assertEqual(prepared.messages[-1], messages[-1])
        self.assertEqual(messages, snapshot)
        self.assertEqual(update["_summarization_event"]["cutoff_message_id"], "current")
        self.assertTrue(diagnostics["compaction_triggered"])

    async def test_oversized_current_request_is_rejected(self):
        manager = ContextManager(ContextConfig())
        message = HumanMessage(content="required current document " * 20000, id="current")
        with self.assertRaises(ContextBudgetError):
            await manager.build_context(request([message]), allow_summary=False)
        self.assertTrue(message.content.endswith("document "))

    async def test_summary_failure_returns_marked_source_excerpts(self):
        manager = ContextManager(ContextConfig())
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=RuntimeError("unavailable")))
        summary = await manager.history.summarize([HumanMessage(content="possibly tomorrow", id="uncertain")], model)
        self.assertIn("extractive_fallback", summary)
        self.assertIn("possibly tomorrow", summary)
        self.assertLessEqual(estimate(summary), 2000)

    async def test_retry_only_repeats_inference_with_smaller_context(self):
        manager = ContextManager(ContextConfig())
        messages = [HumanMessage(content="completed unrelated context " * 300, id="old"), AIMessage(content="done", id="done"),
                    HumanMessage(content="current", id="now")]
        handler = AsyncMock(side_effect=[RuntimeError("exceeds the available context"), ModelResponse(result=[reply()])])
        with patch.object(manager.history, "summarize", new=AsyncMock(return_value='{"important_facts":[]}')):
            await manager.invoke(request(messages), handler)
        self.assertEqual(handler.await_count, 2)
        self.assertLess(len(handler.call_args_list[1].args[0].messages), len(handler.call_args_list[0].args[0].messages))

    async def test_mixed_final_and_functional_calls_do_not_execute(self):
        manager = ContextManager(ContextConfig())
        mixed = reply()
        mixed.tool_calls += call("set_reminder", {"text": "bad"}, "side-effect").tool_calls
        with self.assertRaisesRegex(ContextBudgetError, "not executed"):
            await manager.invoke(request([HumanMessage(content="hello")]), AsyncMock(return_value=ModelResponse(result=[mixed])))

    async def test_serialized_guard_blocks_network_for_oversized_input(self):
        model = client(model="test", api_key="unused", base_url="http://localhost:1/v1", use_responses_api=False,
                       max_retries=0, context_config=replace(ContextConfig(), tokenizer_mode="estimate"))
        hook = model.root_async_client._client.event_hooks["request"][0]
        payload = {"messages": [{"role": "user", "content": "huge " * 30000}], "tools": [definition("tool")], "max_tokens": 8192}
        try:
            with self.assertRaises(ContextBudgetError):
                await hook(httpx.Request("POST", "http://localhost:1/v1/chat/completions", json=payload))
        finally:
            await model.root_async_client.close()
            model.root_client.close()


class GraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_verification_is_inline_only_on_matching_turns(self):
        model = ScriptedChat()
        body = (Path(__file__).resolve().parents[1] / "skills/reasoning-verification/SKILL.md"
                ).read_text(encoding="utf-8").partition("\n---\n")[2].strip()
        async with (AsyncSqliteSaver.from_conn_string(":memory:") as saver,
                    AsyncSqliteStore.from_conn_string(":memory:") as store):
            saver.serde = checkpoint_serializer()
            await store.setup()
            agent = build_agent(model, [], "Test assistant.", api_token="unused", checkpointer=saver, store=store)
            config = {"configurable": {"thread_id": "verification"}}
            ctx = ChatContext(chat_id=1, timezone="Asia/Bangkok")
            for text, inline in [("17 × 23", True), ("Find a route satisfying all constraints", True),
                                 ("Prove the answer is optimal", True), ("Weather on 2026-12-12", False)]:
                model._calls.clear()
                result = await agent.ainvoke({"messages": [HumanMessage(content=text)]}, config=config, context=ctx)
                self.assertEqual(_final_text(result), "done")
                self.assertEqual(len(model._calls), 1)
                system = model._calls[0][0].text
                self.assertEqual(system.count(body), int(inline))
                self.assertNotIn("/skills/reasoning-verification/SKILL.md", system)
                self.assertIn("tools-usage", system)
                self.assertFalse(any(m.name == "read_file" for m in result["messages"]))

            # A normal tool round has two model calls. Verification adds no third pass.
            model._calls.clear()
            model._steps = [call("read_file", {"file_path": "/skills/tools-usage/SKILL.md"}, "manual"), reply()]
            result = await agent.ainvoke({"messages": [HumanMessage(content="Calculate 4+4")]},
                                        config={"configurable": {"thread_id": "fresh"}}, context=ctx)
            self.assertEqual(_final_text(result), "done")
            self.assertEqual(len(model._calls), 2)
            for messages in model._calls:
                self.assertEqual(messages[0].text.count(body), 1)

    async def test_automatic_summary_event_keeps_original_history_on_next_turn(self):
        model = ScriptedChat()
        original = "Earlier independent topic. " * 5000
        with TemporaryDirectory() as d:
            async with (AsyncSqliteSaver.from_conn_string(str(Path(d) / "checkpoints.sqlite")) as saver,
                        AsyncSqliteStore.from_conn_string(str(Path(d) / "memory.sqlite")) as store):
                saver.serde = checkpoint_serializer()
                await store.setup()
                agent = build_agent(model, [], "Test assistant.", api_token="unused", checkpointer=saver, store=store)
                config = {"configurable": {"thread_id": "compaction"}}
                ctx = ChatContext(chat_id=1, timezone="Asia/Bangkok")
                await agent.ainvoke({"messages": [HumanMessage(content=original, id="original"), AIMessage(content="done", id="old-answer"),
                                                 HumanMessage(content="Solve a ferryman riddle", id="current")]}, config=config, context=ctx)
                saved = await agent.aget_state(config)
                self.assertIsNotNone(saved.values.get("_summarization_event"))
                self.assertEqual(next(m.content for m in saved.values["messages"] if m.id == "original"), original)
                await agent.ainvoke({"messages": [HumanMessage(content="Thanks", id="next")]}, config=config, context=ctx)
                saved = await agent.aget_state(config)
                self.assertEqual(next(m.content for m in saved.values["messages"] if m.id == "original"), original)
                self.assertFalse(any(m.content == original for m in model._calls[-1]))

    async def test_concurrent_graphs_keep_tool_context_and_artifacts_isolated(self):
        from tools.turn import current_turn
        from tools.reminders import active_chat_id
        from deepagents.backends.utils import create_file_data

        @tool
        async def observe_context() -> str:
            """Return the current test context."""
            await asyncio.sleep(.01)
            return json.dumps({"user": current_turn().user_id, "chat": active_chat_id()})

        class ContextChat(ScriptedChat):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                seen = any(isinstance(m, ToolMessage) and m.name == "observe_context" for m in messages)
                return ChatResult(generations=[ChatGeneration(message=reply() if seen else call("observe_context", {}, "observe"))])

        with TemporaryDirectory() as d:
            async with (AsyncSqliteSaver.from_conn_string(str(Path(d) / "checkpoints.sqlite")) as saver,
                        AsyncSqliteStore.from_conn_string(str(Path(d) / "memory.sqlite")) as store):
                saver.serde = checkpoint_serializer()
                await store.setup()
                agent = build_agent(ContextChat(), [observe_context], "Test assistant.", api_token="unused", checkpointer=saver, store=store)
                async def run(identifier):
                    config = {"configurable": {"thread_id": str(identifier)}}
                    inputs = {"messages": [HumanMessage(content="observe_context")]}
                    if identifier == 1:
                        inputs["files"] = {"/large_tool_results/only-one.txt": create_file_data("private one")}
                    await agent.ainvoke(inputs, config=config, context=ChatContext(chat_id=identifier, user_id=identifier, private=True, timezone="Asia/Bangkok"))
                    state = await agent.aget_state(config)
                    observation = next(m for m in state.values["messages"] if isinstance(m, ToolMessage) and m.name == "observe_context")
                    return json.loads(observation.content), state.values.get("files", {})
                first, second = await asyncio.gather(run(1), run(2))
                self.assertEqual(first[0], {"user": 1, "chat": 1})
                self.assertEqual(second[0], {"user": 2, "chat": 2})
                self.assertNotIn("/large_tool_results/only-one.txt", second[1])
                processor = ToolResultProcessor(ContextConfig())
                self.assertIn("error", processor.retrieve_excerpt(second[1], "/large_tool_results/only-one.txt"))

    async def test_overflow_after_side_effect_does_not_repeat_tool(self):
        effects = []
        @tool
        def set_reminder(text: str) -> str:
            """Record a test reminder, without contacting Telegram."""
            effects.append(text)
            return '{"ok":true,"id":"reminder-one"}'
        model = ScriptedChat()
        model._steps = [call("set_reminder", {"text": "tea"}, "set"), RuntimeError("exceeds the available context"), reply()]
        with TemporaryDirectory() as d:
            async with (AsyncSqliteSaver.from_conn_string(str(Path(d) / "checkpoints.sqlite")) as saver,
                        AsyncSqliteStore.from_conn_string(str(Path(d) / "memory.sqlite")) as store):
                saver.serde = checkpoint_serializer()
                await store.setup()
                agent = build_agent(model, [set_reminder], "Test assistant.", api_token="unused", checkpointer=saver, store=store)
                result = await agent.ainvoke({"messages": [HumanMessage(content="Old topic " * 400), AIMessage(content="done"),
                                                         HumanMessage(content="Remind me about tea")]},
                                            config={"configurable": {"thread_id": "side-effect"}}, context=ChatContext(chat_id=1, timezone="Asia/Bangkok"))
                self.assertEqual(_final_text(result), "done")
                self.assertEqual(effects, ["tea"])

    async def test_archive_reads_are_bounded_and_do_not_mutate_source(self):
        from deepagents.backends.utils import create_file_data
        model = ScriptedChat()
        model._steps = [call("read_file", {"file_path": "/conversation_history/old.md", "offset": 0, "limit": 100000}, "archive"), reply()]
        original = "historical passage\n" * 20000
        with TemporaryDirectory() as d:
            async with (AsyncSqliteSaver.from_conn_string(str(Path(d) / "checkpoints.sqlite")) as saver,
                        AsyncSqliteStore.from_conn_string(str(Path(d) / "memory.sqlite")) as store):
                saver.serde = checkpoint_serializer()
                await store.setup()
                agent = build_agent(model, [], "Test assistant.", api_token="unused", checkpointer=saver, store=store)
                config = {"configurable": {"thread_id": "archive"}}
                await agent.ainvoke({"messages": [HumanMessage(content="Read previous history")],
                                     "files": {"/conversation_history/old.md": create_file_data(original)}}, config=config,
                                    context=ChatContext(chat_id=1, timezone="Asia/Bangkok"))
                state = await agent.aget_state(config)
                self.assertEqual(file_text(state.values["files"]["/conversation_history/old.md"]), original)
                outputs = [m for m in model._calls[-1] if isinstance(m, ToolMessage)]
                self.assertTrue(outputs)
                self.assertTrue(all(estimate(m.content) <= 3000 for m in outputs))
                raw = next(m for m in state.values["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "archive")
                self.assertLess(len(body_text(raw.content)), len(original) // 10)

    async def test_discovery_tool_rounds_and_raw_result_survive_restart(self):
        raw = "source evidence\n" * 10000
        effects = []

        @tool
        def get_weather(place: str = "") -> str:
            """Return a weather observation."""
            effects.append(place)
            return raw

        model = ScriptedChat()
        model._steps = [call("discover_tools", {"query": "get_weather"}, "discover"),
                        call("get_weather", {"place": "Bangkok"}, "weather"), reply()]
        with TemporaryDirectory() as d:
            config = {"configurable": {"thread_id": "one"}}
            async with (AsyncSqliteSaver.from_conn_string(str(Path(d) / "checkpoints.sqlite")) as saver,
                        AsyncSqliteStore.from_conn_string(str(Path(d) / "memory.sqlite")) as store):
                saver.serde = checkpoint_serializer()
                await store.setup()
                agent = build_agent(model, [get_weather], "Test assistant.", api_token="unused", checkpointer=saver, store=store)
                result = await agent.ainvoke({"messages": [HumanMessage(content="Hello.")]}, config=config, context=ChatContext(chat_id=1, timezone="Asia/Bangkok"))
                self.assertEqual(_final_text(result), "done")
                self.assertEqual(effects, ["Bangkok"])
                self.assertNotIn("get_weather", model._schemas[0])
                self.assertIn("get_weather", model._schemas[1])
                saved = await agent.aget_state(config)
                self.assertTrue(any(isinstance(m, ToolMessage) and m.content == raw for m in saved.values["messages"]))
                self.assertTrue(any(file_text(value) == raw for value in saved.values["files"].values()))
                self.assertTrue(all(len(body_text(m.content)) < len(raw) for m in model._calls[-1] if isinstance(m, ToolMessage)))
            async with (AsyncSqliteSaver.from_conn_string(str(Path(d) / "checkpoints.sqlite")) as saver,
                        AsyncSqliteStore.from_conn_string(str(Path(d) / "memory.sqlite")) as store):
                saver.serde = checkpoint_serializer()
                await store.setup()
                restarted = build_agent(ScriptedChat(), [get_weather], "Test assistant.", api_token="unused", checkpointer=saver, store=store)
                checkpoint = await restarted.aget_state(config)
                self.assertTrue(any(isinstance(m, ToolMessage) and m.content == raw for m in checkpoint.values["messages"]))

    async def test_task_local_chat_and_user_context(self):
        from tools.turn import set_turn, current_turn
        from tools.reminders import set_active_chat, active_chat_id
        async def turn(identifier):
            set_turn(identifier, True, {"name": str(identifier)})
            set_active_chat(identifier)
            await asyncio.sleep(.01)
            return current_turn().user_id, active_chat_id()
        self.assertEqual(await asyncio.gather(turn(1), turn(2)), [(1, 1), (2, 2)])


from agents.tool_results import body_text
