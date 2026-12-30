"""Cheap, deterministic tool routing with explicit progressive discovery."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.utils.function_calling import convert_to_openai_tool

from agents.token_budget import estimate
from agents.email_context import EMAIL, PATTERN

CATEGORIES = {
    "email": EMAIL,
    "weather": {"get_weather"},
    "currency": {"get_exchange_rate"},
    "reasoning": {"run_code"},
    "time": {"get_current_time"},
    "reminders": {"set_reminder", "list_reminders", "cancel_reminder"},
    "research": {"web_search", "search_web", "read_web_page"},
    "filesystem": {"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep"},
    "profile": {"update_profile", "read_file", "edit_file"},
    "history": {"search_conversation_history", "retrieve_tool_result", "compact_conversation"},
}
KEYWORDS = {
    "email": PATTERN,
    # Prompt-only. Never grant tools or change generation profiles for this match.
    "verification": (
        r"\b(?:calculat(?:e|ing|ion|ions)|math(?:s|ematics|ematical)?|arithmetic|algebra|geometry|"
        r"equations?|probability|logic(?:al)?|deduce|riddles?|puzzles?|ferryman|"
        r"constraints?|prove|optimal(?:ity)?|optimi[sz]ation|minimi[sz]e|maximi[sz]e|"
        r"fewest|how many (?:ways|combinations|permutations)|sum of|total cost|shortest path|minimum (?:cost|total|number)|"
        r"analy[sz](?:e|ing)|analysis|analytical|trade[- ]?offs?|algorithms?|algorithmic|"
        r"complexity|big[- ]?o|recurrence|invariants?|dynamic programming|proof of correctness)\b|"
        r"\bsolve\b|\b(?:if|given)\b.{1,512}\b(?:then|must|implies)\b|"
        r"\d\s*[+*×÷=^%−]\s*\d|(?<![\d/-])\d+\s*[-/]\s*\d+(?![\d/-])|"
        r"คำนวณ|ปริศนา|ตรรกะ|พิสูจน์|วิเคราะห์|गणना|计算|逻辑|证明|分析"
    ),
    "weather": r"weather|forecast|temperature|rain|อากาศ|ฝน|मौसम|天气",
    "currency": r"currency|exchange|convert.*(?:usd|thb|eur|baht)|อัตราแลก|สกุลเงิน|विनिमय|汇率",
    "reasoning": r"calculat|math|solve|riddle|ferryman|puzzle|how many|คำนวณ|ปริศนา|गणना|计算|\d\s*[+*/=]\s*\d",
    "time": (
        r"\b(?:current time|what(?:'s| is) the time|what time|clock|timezone|"
        r"what(?:'s| is) the date|what date|today's date|what day|weekday|"
        r"day of (?:the )?week|get_current_time)\b|"
        r"\b(?:time|date|day|today|tomorrow|yesterday|now)\b(?!\s+complexity)|"
        r"เวลา|กี่โมง|วันที่|วันนี้|พรุ่งนี้|เมื่อวาน|ตอนนี้|"
        r"समय|तारीख|आज|अभी|时间|几点|日期|今天|现在"
    ),
    "reminders": r"remind|reminder|แจ้งเตือน|เตือนฉัน|याद दिला|提醒",
    "research": r"search|research|look up|latest|news|sources?|https?://|ค้นหา|ข่าว|खोज|搜索",
    "filesystem": r"file|document|code|python|script|folder|ไฟล์|โค้ด|फ़ाइल|文件|/skills/|/memories/",
    "profile": r"remember|my name|my timezone|my language|prefer|profile|forget|จำไว้|ชื่อฉัน|याद रख|记住",
    "history": r"earlier|previous|history|last time|archive|ก่อนหน้านี้|ประวัติ|पिछली|之前",
}


def tool_name(tool: Any) -> str:
    if isinstance(tool, dict):
        return tool.get("function", tool).get("name", "")
    return getattr(tool, "name", getattr(tool, "__name__", ""))


def schema(tool: Any) -> dict:
    return convert_to_openai_tool(tool)


class ToolSelector:
    def needs_verification(self, text: str) -> bool:
        # Use only the current request, never inherited tool categories or encoded media.
        text = re.sub(r"https?://\S+", "", text.strip(), flags=re.I)
        if re.match(r"(?:please\s+)?(?:remind me|remember|translate|proofread|rewrite|summarize)\b", text, re.I):
            return False
        return bool(re.search(KEYWORDS["verification"], text, re.I))

    def categories(self, text: str) -> set[str]:
        return {category for category, pattern in KEYWORDS.items()
                if category != "verification" and re.search(pattern, text, re.I)}

    def task_type(self, text: str) -> str:
        if re.search(r"code|python|script|program|โค้ด|编程", text, re.I):
            return "coding"
        categories = self.categories(text)
        if "reasoning" in categories:
            return "reasoning"
        return "research" if "research" in categories else "general"

    def discover_tools(self, query: str, authorized_tools: list) -> list[str]:
        categories = self.categories(query) | ({query.lower()} & CATEGORIES.keys())
        wanted = set().union(*(CATEGORIES[c] for c in categories)) if categories else set()
        words = set(re.findall(r"[\w]+", query.lower()))
        matches = []
        for tool in authorized_tools:
            name = tool_name(tool)
            description = getattr(tool, "description", "")
            terms = set(re.findall(r"[\w]+", (name.replace("_", " ") + " " + description).lower()))
            if name in wanted or name.lower() in query.lower() or words & terms:
                matches.append(name)
        if "email" in categories:
            matches.sort(key=lambda name: name not in EMAIL)
        return matches[:5]

    def select_tools(self, user_message: str, conversation_context: list, available_tools: list,
                     token_budget: int, discovered: list[str] = ()) -> list:
        text = user_message
        # Short follow-ups inherit the immediately preceding user intent only.
        if len(text.split()) < 8:
            humans = [m for m in conversation_context if m.type == "human"]
            if len(humans) > 1:
                text += "\n" + str(humans[-2].content)[:1000]
        categories = self.categories(text)
        wanted = {"read_file", "discover_tools"}
        wanted.update(discovered)
        for category in categories:
            wanted.update(CATEGORIES[category])
        # An active call can need a follow-up in the same category.
        latest = max((i for i, m in enumerate(conversation_context) if m.type == "human"), default=0)
        for message in conversation_context[latest:]:
            for call in getattr(message, "tool_calls", []):
                name = call["name"]
                wanted.add(name)
                for members in CATEGORIES.values():
                    if name in members:
                        wanted.update(members)
        # Every relevant tool is kept even if the soft target needs borrowing.
        # No schema is shortened and no selection creates execution permission.
        chosen = [tool for tool in available_tools if tool_name(tool) in wanted]
        used = sum(estimate(schema(tool)) for tool in chosen)
        if used < token_budget and "history" in categories:
            chosen_names = {tool_name(tool) for tool in chosen}
            for tool in available_tools:
                if tool_name(tool) in CATEGORIES["history"] - chosen_names:
                    cost = estimate(schema(tool))
                    if used + cost <= token_budget:
                        chosen.append(tool)
                        used += cost
        return chosen
