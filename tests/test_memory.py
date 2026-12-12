"""Memory reload, seed retry, and summarization keep."""

from __future__ import annotations

import asyncio
import json
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.store.sqlite.aio import AsyncSqliteStore

import tools
from agents.agent import (
    build_agent,
    prediction_recursion_limit,
    strip_history_media,
)
from agents.reply import TelegramReply, checkpoint_serializer
from configs import MAX_PREDICTION_ROUNDS
from configs.settings import first_owner_id
from deepagents.backends.utils import create_file_data
from logger import configure_tool_log, log_call
from model import ChatContext
from tools.lookup import get_weather, quote_currency, weather_target
from tools.memory import (
    AGENTS_PATH,
    ARCHIVE_PATH,
    GENERIC_NAMESPACE,
    LEGACY_NAMESPACE,
    PersonalMemoryBackend,
    memory_namespace,
    memory_write_error,
    seed_memory,
    user_namespace,
)
from tools.profile import (
    active_timezone,
    apply_update,
    configure_profile,
    update_profile,
    write_profile,
)
from tools.reminders import resolve_due
from tools.turn import clear_turn, set_turn

_CALLS: list[list[BaseMessage]] = []
_TOOL_NAMES: list[str] = []
_REPLY_N = 0
_TOOL_ROUNDS = 0
_TOOL_SEEN = 0


def _text(messages: list[BaseMessage]) -> str:
    parts: list[str] = []
    for message in messages:
        content = message.content
        if isinstance(content, str):
            parts.append(content)
            continue
        if isinstance(content, list):
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict):
                    parts.append(str(block.get("text") or ""))
            continue
        parts.append(str(content))
    return "\n".join(parts)


def _file_text(item: Any) -> str:
    content = item.value["content"]
    if isinstance(content, list):
        return "".join(content)
    return str(content)


class RecordingChat(BaseChatModel):
    """Returns a fixed reply and keeps the messages it was shown."""

    @property
    def _llm_type(self) -> str:
        return "recording"

    def _get_ls_params(self, **kwargs: Any) -> dict[str, Any]:
        params = super()._get_ls_params(**kwargs)
        params["ls_provider"] = "openai"
        params["ls_model_name"] = "recording"
        return params

    def bind_tools(self, tools: Any, **kwargs: Any) -> RecordingChat:
        del kwargs
        _TOOL_NAMES.clear()
        _TOOL_NAMES.extend(getattr(tool, "name", "") for tool in tools)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        _CALLS.append(list(messages))
        if "TelegramReply" in _TOOL_NAMES:
            global _REPLY_N
            _REPLY_N += 1
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "TelegramReply",
                        "args": {"blocks": [{"text": "ok"}]},
                        "id": f"reply-{_REPLY_N}",
                        "type": "tool_call",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=message)])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop, run_manager, **kwargs)


def _reset_tool_rounds(rounds: int) -> None:
    global _TOOL_ROUNDS, _TOOL_SEEN
    _TOOL_ROUNDS = rounds
    _TOOL_SEEN = 0


@tool
def ping() -> str:
    """Return pong."""
    return "pong"


class ToolThenReply(BaseChatModel):
    """Call ping a fixed number of times, then TelegramReply.

    The counts live on the module so a copied model still sees them.
    """

    @property
    def _llm_type(self) -> str:
        return "tool-then-reply"

    def _get_ls_params(self, **kwargs: Any) -> dict[str, Any]:
        params = super()._get_ls_params(**kwargs)
        params["ls_provider"] = "openai"
        params["ls_model_name"] = "tool-then-reply"
        return params

    def bind_tools(self, tools: Any, **kwargs: Any) -> ToolThenReply:
        del tools, kwargs
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        global _TOOL_SEEN
        _TOOL_SEEN += 1
        if _TOOL_SEEN <= _TOOL_ROUNDS:
            call = {
                "name": "ping",
                "args": {},
                "id": f"ping-{_TOOL_SEEN}",
                "type": "tool_call",
            }
        else:
            call = {
                "name": "TelegramReply",
                "args": {"blocks": [{"text": "done"}]},
                "id": f"reply-{_TOOL_SEEN}",
                "type": "tool_call",
            }
        message = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop, run_manager, **kwargs)


class MemoryTests(unittest.TestCase):
    def test_tools_import_uses_logger(self) -> None:
        self.assertIs(tools.configure_tool_log, configure_tool_log)
        self.assertIs(tools.log_call, log_call)
        self.assertTrue(callable(tools.load_tools))

    def test_corrupt_seed_retries_then_keeps_an_edit(self) -> None:
        asyncio.run(self._corrupt_seed())

    async def _corrupt_seed(self) -> None:
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            db = data / "memory.sqlite"
            (data / "memory.json").write_text("{", encoding="utf-8")
            async with AsyncSqliteStore.from_conn_string(str(db)) as store:
                await store.setup()
                await seed_memory(store, data, 7)
                self.assertIsNone(await store.aget(user_namespace(7), AGENTS_PATH))

                (data / "memory.json").write_text(
                    json.dumps({"memories": {"user": {"nickname": "Zedwick"}}}),
                    encoding="utf-8",
                )
                await seed_memory(store, data, 7)
                item = await store.aget(user_namespace(7), AGENTS_PATH)
                self.assertIsNotNone(item)
                self.assertIn("Zedwick", _file_text(item))

                edited = _file_text(item).replace("Zedwick", "RenamedPerson")
                await store.aput(
                    user_namespace(7),
                    AGENTS_PATH,
                    create_file_data(edited),
                )
                (data / "memory.json").write_text(
                    json.dumps({"memories": {"user": {"nickname": "OtherName"}}}),
                    encoding="utf-8",
                )
                await seed_memory(store, data, 7)
                again = await store.aget(user_namespace(7), AGENTS_PATH)
                text = _file_text(again)
                self.assertIn("RenamedPerson", text)
                self.assertNotIn("OtherName", text)
                self.assertNotIn("Zedwick", text)

    def test_each_turn_rereads_memory(self) -> None:
        asyncio.run(self._reread())

    async def _reread(self) -> None:
        _CALLS.clear()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            (data / "memory.json").write_text(
                json.dumps({"memories": {"user": {"nickname": "Zedwick"}}}),
                encoding="utf-8",
            )
            async with (
                AsyncSqliteSaver.from_conn_string(str(root / "checkpoints.sqlite")) as saver,
                AsyncSqliteStore.from_conn_string(str(root / "memory.sqlite")) as store,
            ):
                saver.serde = checkpoint_serializer()
                await store.setup()
                await seed_memory(store, data, 1)
                agent = build_agent(
                    RecordingChat(),
                    [],
                    "You are a test assistant.",
                    api_token="not-used",
                    checkpointer=saver,
                    store=store,
                )

                async def turn(chat_id: int, user_id: int, text: str) -> None:
                    await agent.ainvoke(
                        {"messages": [{"role": "user", "content": text}]},
                        config={"configurable": {"thread_id": str(chat_id)}},
                        context=ChatContext(
                            chat_id=chat_id,
                            timezone="Asia/Bangkok",
                            user_id=user_id,
                            private=True,
                        ),
                    )

                await turn(1, 1, "first")
                item = await store.aget(user_namespace(1), AGENTS_PATH)
                await store.aput(
                    user_namespace(1),
                    AGENTS_PATH,
                    create_file_data(_file_text(item).replace("Zedwick", "RenamedPerson")),
                )
                await turn(1, 1, "second")
                await turn(2, 2, "other")
                await turn(3, 1, "same person")

        self.assertGreaterEqual(len(_CALLS), 4)
        first, second, other, same = (_text(call) for call in _CALLS[:4])
        self.assertIn("Zedwick", first)
        self.assertNotIn("RenamedPerson", first)
        for skill_name in (
            "memory-management",
            "reminders",
            "interaction-handling",
            "tools-usage",
        ):
            self.assertIn(skill_name, first)
        self.assertNotIn("reasoning-verification", first)
        self.assertIn("RenamedPerson", second)
        self.assertNotIn("Zedwick", second)
        self.assertNotIn("RenamedPerson", other)
        self.assertNotIn("Zedwick", other)
        self.assertIn("RenamedPerson", same)
        self.assertNotIn("Zedwick", same)

    def test_latest_human_image_stays(self) -> None:
        older = HumanMessage(
            content=[
                {"type": "text", "text": "see"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ]
        )
        latest = HumanMessage(
            content=[
                {"type": "text", "text": "now"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}},
            ]
        )
        kept = strip_history_media([older, AIMessage(content="ok"), latest])
        self.assertIsNotNone(kept)
        assert kept is not None
        self.assertIn("Image omitted", str(kept[0].content))
        self.assertNotIn("AAAA", str(kept[0].content))
        self.assertIn("BBBB", str(kept[2].content))

    def test_recursion_limit_fits_tool_rounds(self) -> None:
        asyncio.run(self._recursion_limit())

    async def _recursion_limit(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            (data / "memory.json").write_text(
                json.dumps({"memories": {"user": {"nickname": "Zedwick"}}}),
                encoding="utf-8",
            )
            async with (
                AsyncSqliteSaver.from_conn_string(str(root / "checkpoints.sqlite")) as saver,
                AsyncSqliteStore.from_conn_string(str(root / "memory.sqlite")) as store,
            ):
                saver.serde = checkpoint_serializer()
                await store.setup()
                await seed_memory(store, data, 1)
                agent = build_agent(
                    ToolThenReply(),
                    [ping],
                    "You are a test assistant.",
                    api_token="not-used",
                    checkpointer=saver,
                    store=store,
                )
                limit = prediction_recursion_limit(agent)
                self.assertGreater(limit, 16)

                _reset_tool_rounds(3)
                with self.assertRaises(GraphRecursionError):
                    await agent.ainvoke(
                        {"messages": [{"role": "user", "content": "look"}]},
                        config={
                            "recursion_limit": 16,
                            "configurable": {"thread_id": "short"},
                        },
                        context=ChatContext(chat_id=1, timezone="Asia/Bangkok"),
                    )

                _reset_tool_rounds(MAX_PREDICTION_ROUNDS)
                result = await agent.ainvoke(
                    {"messages": [{"role": "user", "content": "look"}]},
                    config={
                        "recursion_limit": limit,
                        "configurable": {"thread_id": "full"},
                    },
                    context=ChatContext(chat_id=2, timezone="Asia/Bangkok"),
                )
                self.assertIsInstance(result["structured_response"], TelegramReply)

                _reset_tool_rounds(MAX_PREDICTION_ROUNDS)
                again = await agent.ainvoke(
                    {"messages": [{"role": "user", "content": "look again"}]},
                    config={
                        "recursion_limit": limit,
                        "configurable": {"thread_id": "full"},
                    },
                    context=ChatContext(chat_id=2, timezone="Asia/Bangkok"),
                )
                self.assertIsInstance(again["structured_response"], TelegramReply)

    def test_token_keep_cuts_a_short_heavy_thread(self) -> None:
        from agents.history import HistoryCompactor
        from configs.context import ContextConfig
        middleware = HistoryCompactor(ContextConfig())
        messages = [HumanMessage(content="word " * 4000) for _ in range(4)]
        cutoff = middleware.cutoff(messages)
        self.assertGreater(cutoff, 0)
        self.assertLess(cutoff, len(messages))

    def test_first_owner_id_keeps_written_order(self) -> None:
        self.assertEqual(first_owner_id("20, 10"), 20)
        self.assertIsNone(first_owner_id("  "))

    def test_shared_memory_copies_once_onto_the_owner(self) -> None:
        asyncio.run(self._owner_copy())

    async def _owner_copy(self) -> None:
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "memory.json").write_text(
                json.dumps({"memories": {"user": {"nickname": "FromJson"}}}),
                encoding="utf-8",
            )
            async with AsyncSqliteStore.from_conn_string(str(data / "memory.sqlite")) as store:
                await store.setup()
                await store.aput(
                    LEGACY_NAMESPACE,
                    AGENTS_PATH,
                    create_file_data("legacy fact Zedwick"),
                )
                await store.aput(
                    LEGACY_NAMESPACE,
                    ARCHIVE_PATH,
                    create_file_data("archive fact"),
                )
                await seed_memory(store, data, 20)
                owner = user_namespace(20)
                text = _file_text(await store.aget(owner, AGENTS_PATH))
                self.assertIn("Zedwick", text)
                self.assertNotIn("FromJson", text)
                self.assertIn("archive fact", _file_text(await store.aget(owner, ARCHIVE_PATH)))
                self.assertIsNotNone(await store.aget(LEGACY_NAMESPACE, AGENTS_PATH))
                generic = _file_text(await store.aget(GENERIC_NAMESPACE, AGENTS_PATH))
                self.assertIn("How facts are stored", generic)
                self.assertNotIn("Zedwick", generic)

                await store.aput(owner, AGENTS_PATH, create_file_data("owner edit"))
                await seed_memory(store, data, 20)
                self.assertEqual(_file_text(await store.aget(owner, AGENTS_PATH)), "owner edit")

    def test_profile_stays_on_the_private_user(self) -> None:
        asyncio.run(self._profile_prompt())

    async def _profile_prompt(self) -> None:
        _CALLS.clear()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            async with (
                AsyncSqliteSaver.from_conn_string(str(root / "checkpoints.sqlite")) as saver,
                AsyncSqliteStore.from_conn_string(str(root / "memory.sqlite")) as store,
            ):
                saver.serde = checkpoint_serializer()
                await store.setup()
                data = root / "data"
                data.mkdir()
                await seed_memory(store, data, 5)
                await write_profile(
                    store,
                    5,
                    {
                        "name": "Alex",
                        "language": "Thai",
                        "currency": "USD",
                        "timezone": "America/New_York",
                        "home_place": "Bangkok",
                    },
                )
                agent = build_agent(
                    RecordingChat(),
                    [],
                    "You are a test assistant.",
                    api_token="not-used",
                    checkpointer=saver,
                    store=store,
                )
                await agent.ainvoke(
                    {"messages": [{"role": "user", "content": "private"}]},
                    config={"configurable": {"thread_id": "5"}},
                    context=ChatContext(
                        chat_id=5,
                        timezone="Asia/Bangkok",
                        user_id=5,
                        private=True,
                    ),
                )
                await agent.ainvoke(
                    {"messages": [{"role": "user", "content": "group"}]},
                    config={"configurable": {"thread_id": "-100"}},
                    context=ChatContext(
                        chat_id=-100,
                        timezone="Asia/Bangkok",
                        user_id=5,
                        private=False,
                    ),
                )
                backend = PersonalMemoryBackend(store=store, namespace=memory_namespace)
                set_turn(5, False, None)
                rejected = await backend.awrite("/AGENTS.md", "group fact")
                self.assertIn("not private", rejected.error or "")
                generic = _file_text(await store.aget(GENERIC_NAMESPACE, AGENTS_PATH))
                self.assertNotIn("group fact", generic)
                set_turn(5, True, {})
                blocked = await backend.awrite("/profile.json", "{}")
                self.assertIn("update_profile", blocked.error or "")
                kept = _file_text(await store.aget(user_namespace(5), "/profile.json"))
                self.assertIn("Alex", kept)
                clear_turn()

        self.assertGreaterEqual(len(_CALLS), 2)
        private, group = (_text(call) for call in _CALLS[:2])
        self.assertIn("The user's name is Alex.", private)
        self.assertIn("Reply in Thai.", private)
        self.assertIn("Currency: USD.", private)
        self.assertIn("America/New_York", private)
        self.assertNotIn("The user's name is Alex.", group)
        self.assertNotIn("Reply in Thai.", group)
        self.assertNotIn("Currency: USD.", group)
        self.assertIn("Asia/Bangkok", group)
        self.assertNotIn("America/New_York", group)

    def test_profile_validation(self) -> None:
        asyncio.run(self._profile_validation())

    async def _profile_validation(self) -> None:
        with self.assertRaises(ValueError):
            apply_update({}, {"tone": "loud"})
        saved = apply_update(
            {},
            {"name": "Alex", "currency": "usd", "timezone": "Asia/Bangkok", "tone": None},
        )
        self.assertEqual(saved["name"], "Alex")
        self.assertEqual(saved["currency"], "USD")
        self.assertEqual(saved["timezone"], "Asia/Bangkok")
        self.assertNotIn("tone", saved)

        with TemporaryDirectory() as tmp:
            async with AsyncSqliteStore.from_conn_string(str(Path(tmp) / "memory.sqlite")) as store:
                await store.setup()
                configure_profile(store)
                set_turn(8, False, {})
                refused = await update_profile(name="Alex")
                self.assertFalse(refused["ok"])
                set_turn(8, True, {})
                updated = await update_profile(name="Alex", units="imperial")
                self.assertTrue(updated["ok"])
                self.assertEqual(updated["profile"]["units"], "imperial")
                clear_turn()

    def test_tool_defaults_follow_the_private_profile(self) -> None:
        clear_turn()
        self.assertEqual(quote_currency(None), "THB")
        self.assertFalse(get_weather("")["ok"])
        set_turn(
            3,
            True,
            {"currency": "USD", "units": "imperial", "home_place": "Bangkok"},
        )
        self.assertEqual(quote_currency(None), "USD")
        self.assertEqual(quote_currency("EUR"), "EUR")
        self.assertEqual(weather_target(""), ("Bangkok", "fahrenheit", "mph"))
        self.assertEqual(weather_target("Chiang Mai")[0], "Chiang Mai")
        zone = active_timezone()
        self.assertIsNotNone(zone)
        assert zone is not None
        self.assertEqual(zone.key, "Asia/Bangkok")
        due = resolve_due(
            None,
            "09:30",
            now=datetime(2026, 12, 8, 10, 0, tzinfo=zone),
            zone=zone,
        )
        self.assertEqual(due, datetime(2026, 12, 9, 9, 30, tzinfo=zone))
        set_turn(3, False, {"currency": "USD", "home_place": "Bangkok"})
        self.assertIsNone(active_timezone())
        self.assertEqual(quote_currency(None), "THB")
        with self.assertRaises(ValueError):
            weather_target("")
        clear_turn()

    def test_memory_namespace_follows_the_sender(self) -> None:
        private = memory_namespace(
            type("Runtime", (), {"context": ChatContext(chat_id=1, timezone="Asia/Bangkok", user_id=9, private=True)})()
        )
        group = memory_namespace(
            type("Runtime", (), {"context": ChatContext(chat_id=-5, timezone="Asia/Bangkok", user_id=9, private=False)})()
        )
        self.assertEqual(private, ("telegram", "9"))
        self.assertEqual(group, GENERIC_NAMESPACE)
        set_turn(9, True, {})
        self.assertIsNone(memory_write_error("/AGENTS.md"))
        self.assertIn("update_profile", memory_write_error("/profile.json") or "")
        set_turn(9, False, None)
        self.assertIn("not private", memory_write_error("/AGENTS.md") or "")
        clear_turn()


if __name__ == "__main__":
    unittest.main()
