"""Daily date in the prompt, and the current-time tool."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

from langchain.agents.middleware import ModelRequest
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import HumanMessage, SystemMessage

from agents.agent import CHAT_TIMEZONE, chat_context_note, chat_context_prompt
from agents.reply import TelegramReply
from agents.tool_selector import ToolSelector, tool_name
from model import ChatContext
from scripts.finetune.exporter import _instruction, _selected_tools, _tool_catalog
from tools import LOCAL_TOOLS
from tools.clock import get_current_time, today_in
from tools.turn import clear_turn, set_turn


FROZEN_UTC = datetime(2026, 12, 28, 18, 30, 45, tzinfo=timezone.utc)


class FrozenDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return FROZEN_UTC.replace(tzinfo=None)
        return FROZEN_UTC.astimezone(tz)


def definition(name):
    return {"type": "function", "function": {"name": name, "description": name,
            "parameters": {"type": "object", "properties": {}}}}


def prompt_request(chat_id=1, tz="Asia/Bangkok", private=False, user_id=None):
    messages = [HumanMessage(content="hello")]
    return ModelRequest(
        model=SimpleNamespace(),
        messages=messages,
        system_message=SystemMessage(content="Essential rules."),
        tools=[],
        response_format=ToolStrategy(TelegramReply),
        state={"messages": messages},
        runtime=SimpleNamespace(context=ChatContext(
            chat_id=chat_id, timezone=tz, user_id=user_id, private=private,
        )),
    )


class PromptDateTests(unittest.TestCase):
    def tearDown(self):
        clear_turn()

    def test_today_uses_the_named_timezone(self):
        with patch("tools.clock.datetime", FrozenDateTime):
            self.assertEqual(today_in("Asia/Bangkok"), ("Tuesday", "2026-12-29"))
            self.assertEqual(today_in("America/New_York"), ("Monday", "2026-12-28"))
            self.assertEqual(today_in("UTC"), ("Monday", "2026-12-28"))

    def test_prompt_includes_daily_date_without_a_live_clock(self):
        with patch("tools.clock.datetime", FrozenDateTime):
            note = chat_context_note(42, "Asia/Bangkok")
        self.assertIn("This Telegram chat id is 42.", note)
        self.assertIn("State every time in Asia/Bangkok.", note)
        self.assertIn("Today is Tuesday, 2026-12-29.", note)
        self.assertIn("get_current_time", note)
        self.assertNotRegex(note, r"\d{2}:\d{2}")

    def test_prompt_falls_back_to_chat_timezone(self):
        clear_turn()
        with patch("tools.clock.datetime", FrozenDateTime):
            request = prompt_request(chat_id=7, tz=CHAT_TIMEZONE)
            handler_prompt = {}

            def handler(prepared):
                handler_prompt["text"] = prepared.system_message.content
                return prepared

            chat_context_prompt.wrap_model_call(request, handler)
        text = handler_prompt["text"]
        self.assertIn("State every time in Asia/Bangkok.", text)
        self.assertIn("Today is Tuesday, 2026-12-29.", text)
        self.assertNotRegex(text.split("Today is", 1)[1], r"\d{2}:\d{2}")

    def test_private_profile_timezone_changes_the_date(self):
        set_turn(3, True, {"timezone": "America/New_York"})
        with patch("tools.clock.datetime", FrozenDateTime):
            request = prompt_request(chat_id=3, tz="Asia/Bangkok", private=True, user_id=3)
            captured = {}

            def handler(prepared):
                captured["text"] = prepared.system_message.content
                return prepared

            chat_context_prompt.wrap_model_call(request, handler)
        text = captured["text"]
        self.assertIn("State every time in America/New_York.", text)
        self.assertIn("Today is Monday, 2026-12-28.", text)
        self.assertIn("Timezone: America/New_York.", text)

    def test_same_day_prompt_is_stable(self):
        with patch("tools.clock.datetime", FrozenDateTime):
            first = chat_context_note(1, "Asia/Bangkok")
            second = chat_context_note(1, "Asia/Bangkok")
        self.assertEqual(first, second)


class CurrentTimeToolTests(unittest.TestCase):
    def tearDown(self):
        clear_turn()

    def test_default_timezone_is_bangkok_without_a_private_profile(self):
        clear_turn()
        with patch("tools.clock.datetime", FrozenDateTime):
            result = get_current_time()
        self.assertTrue(result["ok"])
        self.assertEqual(result["timezone"], "Asia/Bangkok")
        self.assertEqual(result["date"], "2026-12-29")
        self.assertEqual(result["weekday"], "Tuesday")
        self.assertEqual(result["time"], "01:30:45")
        self.assertEqual(result["iso"], "2026-12-29T01:30:45+07:00")

    def test_private_profile_timezone_is_the_default(self):
        set_turn(3, True, {"timezone": "America/New_York"})
        with patch("tools.clock.datetime", FrozenDateTime):
            result = get_current_time()
        self.assertTrue(result["ok"])
        self.assertEqual(result["timezone"], "America/New_York")
        self.assertEqual(result["date"], "2026-12-28")
        self.assertEqual(result["weekday"], "Monday")
        self.assertEqual(result["time"], "13:30:45")
        self.assertTrue(result["iso"].startswith("2026-12-28T13:30:45"))

    def test_explicit_timezone(self):
        with patch("tools.clock.datetime", FrozenDateTime):
            tokyo = get_current_time("Asia/Tokyo")
            utc = get_current_time("UTC")
        self.assertEqual(tokyo["timezone"], "Asia/Tokyo")
        self.assertEqual(tokyo["date"], "2026-12-29")
        self.assertEqual(tokyo["time"], "03:30:45")
        self.assertEqual(utc["timezone"], "UTC")
        self.assertEqual(utc["iso"], "2026-12-28T18:30:45+00:00")

    def test_invalid_timezone_is_rejected(self):
        result = get_current_time("Not/AZone")
        self.assertFalse(result["ok"])
        self.assertIn("not a timezone", result["error"])
        self.assertEqual(result["timezone"], "Not/AZone")

    def test_selector_matches_time_date_and_day_queries(self):
        selector = ToolSelector()
        tools = [definition(n) for n in (
            "get_current_time", "get_weather", "set_reminder", "read_file", "discover_tools",
        )]

        def names(text):
            return {tool_name(t) for t in selector.select_tools(text, [HumanMessage(content=text)], tools, 2000)}

        for text in (
            "what time is it",
            "what's the date today",
            "what day is it",
            "current time in Tokyo",
            "กี่โมงแล้ว",
            "วันนี้วันอะไร",
        ):
            with self.subTest(text=text):
                self.assertIn("get_current_time", names(text))
        self.assertNotIn("get_current_time", names("Check the time complexity of this Python function"))
        self.assertIn("get_current_time", selector.discover_tools("get_current_time", tools))

    def test_finetune_catalog_keeps_the_core_prompt_and_lists_the_tool(self):
        self.assertIn("get_current_time", {fn.__name__ for fn in LOCAL_TOOLS})
        self.assertIn("get_current_time", _tool_catalog())
        names = [tool["function"]["name"] for tool in _selected_tools("what time is it", [], [])]
        self.assertIn("get_current_time", names)
        self.assertIn("TelegramReply", _instruction())
        self.assertNotIn("Today is", _instruction())


if __name__ == "__main__":
    unittest.main()
