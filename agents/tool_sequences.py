"""Pair tool calls only with the contiguous results following their assistant."""
import json
from collections import Counter

from agents.token_budget import ContextBudgetError
from model.retries import active_metrics


def matched_sequences(messages, *, wire=False):
    """Yield assistant indexes, paired calls and accepted tool result indexes."""
    def role(message):
        return message.get("role") if wire else message.type

    human, assistant = ("user", "assistant") if wire else ("human", "ai")
    latest = max((i for i, m in enumerate(messages) if role(m) == human), default=0)
    for i, message in enumerate(messages):
        if role(message) != assistant:
            continue
        if wire:
            calls = message.get("tool_calls") or []
            malformed = set()
            for n, call in enumerate(calls):
                if not valid_arguments(call):
                    malformed.add(n)
            invalid_ids = []
        else:
            calls = message.tool_calls
            malformed = set()
            invalid_ids = [c.get("id") for c in message.invalid_tool_calls]
        ids = Counter(c.get("id") for c in calls)
        ids.update(invalid_ids)
        pending = {c["id"]: n for n, c in enumerate(calls)
                   if n not in malformed and c.get("id") and ids[c["id"]] == 1}
        matched, results = set(), set()
        j = i + 1
        while j < len(messages) and role(messages[j]) == "tool":
            key = messages[j].get("tool_call_id") if wire else messages[j].tool_call_id
            if key in pending:
                matched.add(pending.pop(key))
                results.add(j)
            j += 1
        if i >= latest and len(matched) < len(calls) - len(malformed):
            raise ContextBudgetError("An active tool call has no unambiguous result. Please retry the message; tools were not replayed.")
        if turn := active_metrics.get():
            turn.history_calls_removed += len(calls) - len(matched) + len(invalid_ids)
        yield i, [c for n, c in enumerate(calls) if n in matched], results


def valid_arguments(call):
    args = (call.get("function") or {}).get("arguments")
    try:
        return isinstance(json.loads(args) if isinstance(args, str) else args, dict)
    except (TypeError, ValueError):
        return False
