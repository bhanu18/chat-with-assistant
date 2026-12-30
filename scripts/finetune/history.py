"""Reconstruct the last committed root thread without starting a worker."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import re
import sqlite3

import json

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import _messages_delta_reducer

from agents.reply import TelegramReply, checkpoint_serializer, render_reply

# Marker appended when a bulky tool result is shortened for the training budget.
TRUNCATION_MARKER = "\n...[truncated]"


class ReviewError(Exception):
    """An error safe to display without checkpoint data or exception details."""


class _Reader(SqliteSaver):
    def setup(self) -> None:
        # SqliteSaver's normal setup runs DDL and changes journal mode.
        self._has_task_path = any(row[1] == "task_path" for row in self.conn.execute("PRAGMA table_info(writes)"))


def _connect(folder: Path) -> sqlite3.Connection:
    path = folder / "checkpoints.sqlite"
    if not path.is_file():
        raise ReviewError("No checkpoints.sqlite found. Check DATA_DIR or start a private chat first.")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def private_threads(folder: Path) -> list[str]:
    with closing(_connect(folder)) as db:
        rows = db.execute("SELECT DISTINCT thread_id FROM checkpoints WHERE checkpoint_ns='' ORDER BY thread_id")
        return [key for (key,) in rows if re.fullmatch(r"[1-9][0-9]{0,18}", key)]


def messages(folder: Path, thread: str) -> list[BaseMessage]:
    with closing(_connect(folder)) as db:
        db.execute("BEGIN")
        reader = _Reader(db, serde=checkpoint_serializer())
        latest = reader.get_tuple({"configurable": {"thread_id": thread, "checkpoint_ns": ""}})
        if latest is None:
            raise ReviewError("Chat unavailable. Refresh the account list.")
        # A snapshot is already complete. Otherwise use the same reducer as
        # DeepAgentState, including removals, replacements and snapshot resets.
        seed = latest.checkpoint["channel_values"].get("messages")
        channel = DeltaChannel(_messages_delta_reducer)
        if seed is not None:
            return channel.from_checkpoint(seed).get()
        history = reader.get_delta_channel_history(config=latest.config, channels=["messages"])["messages"]
        restored = channel.from_checkpoint(history.get("seed"))
        restored.replay_writes(history["writes"])
        return restored.get()


def _answer(turn: list[BaseMessage]) -> str:
    if not turn:
        return ""
    last = turn[-1]
    if isinstance(last, AIMessage):
        finish = last.response_metadata.get("finish_reason") or last.response_metadata.get("normalized_finish_reason")
        if (finish in (None, "stop") and not last.tool_calls and not last.invalid_tool_calls
                and not last.additional_kwargs.get("tool_calls")):
            return last.text.strip()
    if (len(turn) >= 2 and isinstance(last, ToolMessage) and last.name == "TelegramReply"
            and last.status == "success" and isinstance(turn[-2], AIMessage)):
        ai = turn[-2]
        finish = ai.response_metadata.get("finish_reason") or ai.response_metadata.get("normalized_finish_reason")
        if finish in (None, "stop", "tool_calls") and len(ai.tool_calls) == 1 and not ai.invalid_tool_calls:
            call = ai.tool_calls[0]
            if call["name"] == "TelegramReply" and call["id"] and call["id"] == last.tool_call_id:
                try:
                    return render_reply(TelegramReply.model_validate(call["args"]))
                except ValueError:
                    pass
    return ""


# Telegram inserts these wrappers before submitting non-text and quoted inputs.
_WRAPPED = re.compile(
    r"^(?:This message was forwarded from|The user (?:edited|shared|is replying|reacted|sent)\b"
    r"|--- file:|Conversation summary\b)", re.I | re.M
)


def _review_window(history, limit):
    from agents.email_context import split_history
    regular, mail, _ = split_history(history)
    starts = [m for m in history if isinstance(m, HumanMessage)][-limit:]
    selected = {id(m) for m in starts}
    return (regular, [i for i, m in enumerate(regular) if id(m) in selected],
            sum(id(m) in selected for m in mail))


def recent_pairs(history: list[BaseMessage], limit: int) -> list[tuple[str, str]]:
    """Use the last N human inputs, even when some have no eligible reply."""
    history, starts, _ = _review_window(history, limit)
    pairs = []
    for start, end in zip(starts, starts[1:] + [len(history)]):
        user = history[start]
        if user.additional_kwargs.get("lc_source") or not isinstance(user.content, str):
            continue
        question = user.content.strip()
        if not question or question.startswith("/") or _WRAPPED.search(question):
            continue
        answer = _answer(history[start + 1:end])
        if answer:
            pairs.append((question, answer))
    return pairs


def _finish_reason(message: AIMessage) -> str | None:
    return message.response_metadata.get("finish_reason") or message.response_metadata.get("normalized_finish_reason")


def _visible_text(message: AIMessage) -> str:
    text = message.text if isinstance(message.text, str) else ""
    if not text and isinstance(message.content, str):
        text = message.content
    return text.strip()


def _plain_args(name: str, args: object) -> dict | None:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if name == "TelegramReply":
        try:
            return TelegramReply.model_validate(args).model_dump()
        except (TypeError, ValueError):
            return None
    return args if isinstance(args, dict) else None


def _tool_text(message: ToolMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, default=str)


def trim_tool_output(text: str, max_chars: int) -> str:
    if max_chars < 1:
        raise ReviewError("Choose a positive tool-output character limit.")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + TRUNCATION_MARKER


def _openai_call(call_id: str, name: str, args: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":"))},
    }


def _eligible_question(user: HumanMessage) -> str:
    if user.additional_kwargs.get("lc_source") or not isinstance(user.content, str):
        return ""
    question = user.content.strip()
    if not question or question.startswith("/") or _WRAPPED.search(question):
        return ""
    return question


def _trajectory_turn(turn: list[BaseMessage], max_tool_chars: int) -> tuple[list[dict], list[str]] | None:
    """Return OpenAI-style messages after the user turn, plus tool names used."""
    exported: list[dict] = []
    used: list[str] = []
    index = 0
    while index < len(turn):
        message = turn[index]
        if isinstance(message, SystemMessage):
            index += 1
            continue
        if not isinstance(message, AIMessage):
            return None
        if message.invalid_tool_calls:
            return None
        finish = _finish_reason(message)
        calls = list(message.tool_calls or [])
        if not calls:
            if (finish not in (None, "stop") or message.additional_kwargs.get("tool_calls")
                    or index != len(turn) - 1):
                return None
            text = _visible_text(message)
            if not text:
                return None
            exported.append({"role": "assistant", "content": text})
            return exported, used

        if finish not in (None, "stop", "tool_calls"):
            return None
        parsed = []
        for call in calls:
            call_id, name = call.get("id"), call.get("name")
            args = _plain_args(name or "", call.get("args"))
            if not call_id or not name or args is None:
                return None
            parsed.append((call_id, name, args))

        names = [name for _, name, _ in parsed]
        reply_only = names == ["TelegramReply"]
        if "TelegramReply" in names and not reply_only:
            return None

        results: dict[str, ToolMessage] = {}
        cursor = index + 1
        while cursor < len(turn) and isinstance(turn[cursor], ToolMessage):
            result = turn[cursor]
            if result.status != "success" or not result.tool_call_id or result.tool_call_id in results:
                return None
            results[result.tool_call_id] = result
            cursor += 1
        if set(results) != {call_id for call_id, _, _ in parsed}:
            return None
        for call_id, name, _ in parsed:
            result = results[call_id]
            if result.name and result.name != name:
                return None

        exported.append({
            "role": "assistant",
            "content": _visible_text(message),
            "tool_calls": [_openai_call(call_id, name, args) for call_id, name, args in parsed],
        })
        if reply_only:
            if cursor != len(turn):
                return None
            used.append("TelegramReply")
            return exported, used

        for call_id, name, _ in parsed:
            exported.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": trim_tool_output(_tool_text(results[call_id]), max_tool_chars),
            })
            if name not in used:
                used.append(name)
        index = cursor
    return None


def recent_trajectories(history: list[BaseMessage], limit: int,
                        max_tool_chars: int = 800, *, counts=None) -> list[tuple[str, list[dict], list[str]]]:
    """Use the last N human inputs. ``limit`` 0 keeps every eligible turn."""
    history, starts, skipped = _review_window(history, limit)
    if counts is not None:
        counts["gmail"] = skipped
    trajectories = []
    for start, end in zip(starts, starts[1:] + [len(history)]):
        question = _eligible_question(history[start])
        if not question:
            continue
        extracted = _trajectory_turn(history[start + 1:end], max_tool_chars)
        if extracted:
            body, used = extracted
            trajectories.append((question, body, used))
    return trajectories
