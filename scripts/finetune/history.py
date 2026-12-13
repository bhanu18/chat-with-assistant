"""Reconstruct the last committed root thread without starting a worker."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import re
import sqlite3

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import _messages_delta_reducer

from agents.reply import TelegramReply, checkpoint_serializer, render_reply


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


def recent_pairs(history: list[BaseMessage], limit: int) -> list[tuple[str, str]]:
    """Use the last N human inputs, even when some have no eligible reply."""
    starts = [i for i, message in enumerate(history) if isinstance(message, HumanMessage)][-limit:]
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
