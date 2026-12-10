"""Chat client for LM Studio that keeps Qwen's think step on tool turns."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)
INVALID_TOOL_NOTE = "[An earlier tool call had invalid arguments and was not executed.]"


def sanitize_tool_history(payload: dict) -> dict:
    """Do not replay malformed arguments to a server that parses tool history.

    This only filters already-serialized history. It never invents arguments or
    executes a repaired call. Valid calls and their reasoning remain unchanged.
    """
    dropped_ids = set()
    for message in payload.get("messages", []):
        if message.get("role") != "assistant" or not message.get("tool_calls"):
            continue
        valid = []
        for call in message["tool_calls"]:
            args = call.get("function", {}).get("arguments")
            try:
                parsed = json.loads(args) if isinstance(args, str) else args
                is_valid = isinstance(parsed, dict)
            except (TypeError, ValueError):
                is_valid = False
            if is_valid:
                valid.append(call)
            else:
                if call.get("id"):
                    dropped_ids.add(call["id"])
        if len(valid) == len(message["tool_calls"]):
            continue
        logger.warning("Omitted %d invalid historical tool call(s)", len(message["tool_calls"]) - len(valid))
        if valid:
            message["tool_calls"] = valid
        else:
            message.pop("tool_calls", None)
        content = message.get("content")
        if isinstance(content, list):
            message["content"] = [*content, {"type": "text", "text": INVALID_TOOL_NOTE}]
        else:
            message["content"] = ((content or "") + "\n" + INVALID_TOOL_NOTE).strip()
    if dropped_ids:
        payload["messages"] = [m for m in payload["messages"]
                               if not (m.get("role") == "tool" and m.get("tool_call_id") in dropped_ids)]
    return payload


def keep_reasoning_chunk(
    client: ChatOpenAI,
    chunk: dict,
    default_chunk_class: type,
    base_generation_info: dict | None,
) -> Any:
    """Copy Qwen's think step onto the streamed message.

    LM Studio sends it as ``reasoning_content``. The stock client drops it.
    """
    generation = ChatOpenAI._convert_chunk_to_generation_chunk(
        client, chunk, default_chunk_class, base_generation_info
    )
    if generation is None:
        return None
    choices = chunk.get("choices") or chunk.get("chunk", {}).get("choices") or []
    if not choices:
        return generation
    delta = choices[0].get("delta") or {}
    reasoning = delta.get("reasoning_content")
    message = generation.message
    if isinstance(reasoning, str) and reasoning and isinstance(message, AIMessageChunk):
        message.additional_kwargs["reasoning_content"] = reasoning
    return generation


def _reasoning_text(message: Any) -> str:
    if message is None:
        return ""
    if isinstance(message, dict):
        value = message.get("reasoning_content")
    else:
        extra = getattr(message, "__pydantic_extra__", None) or getattr(message, "model_extra", None) or {}
        value = extra.get("reasoning_content") if isinstance(extra, dict) else None
        if not isinstance(value, str) or not value:
            dumped = message.model_dump() if hasattr(message, "model_dump") else {}
            value = dumped.get("reasoning_content") if isinstance(dumped, dict) else None
    return value if isinstance(value, str) else ""


def _choice_messages(response: Any) -> list[Any]:
    if isinstance(response, dict):
        choices = response.get("choices") or []
        return [
            choice.get("message") if isinstance(choice, dict) else None
            for choice in choices
        ]
    choices = getattr(response, "choices", None) or []
    return [getattr(choice, "message", None) for choice in choices]


def keep_reasoning_result(
    client: ChatOpenAI,
    response: Any,
    generation_info: dict | None = None,
) -> Any:
    """Copy Qwen's think step onto a non-streaming assistant message.

    ``ainvoke`` uses this path. The chunk hook never sees it, and the stock
    client drops ``reasoning_content`` while building the message.
    """
    result = ChatOpenAI._create_chat_result(client, response, generation_info)
    for generation, raw in zip(result.generations, _choice_messages(response), strict=False):
        reasoning = _reasoning_text(raw)
        message = generation.message
        if reasoning and isinstance(message, AIMessage):
            message.additional_kwargs["reasoning_content"] = reasoning
    return result


def echo_reasoning(client: ChatOpenAI, payload: dict, incoming: Any) -> dict:
    """Send the think step back with the assistant tool call.

    Without it, the next turn stops after a short think and the reply is empty.
    """
    api_messages = payload.get("messages")
    if not isinstance(api_messages, list):
        return payload
    lc_messages = client._convert_input(incoming).to_messages()
    if len(lc_messages) != len(api_messages):
        return payload
    for src, dst in zip(lc_messages, api_messages):
        if not isinstance(dst, dict) or dst.get("role") != "assistant":
            continue
        reasoning = getattr(src, "additional_kwargs", {}).get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            dst["reasoning_content"] = reasoning
    return payload


def client(**kwargs: Any) -> ChatOpenAI:
    """OpenAI client for LM Studio that keeps ``reasoning_content`` on tool turns."""
    client = ChatOpenAI(**kwargs)
    request_payload = client._get_request_payload

    def convert_chunk(
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> Any:
        return keep_reasoning_chunk(client, chunk, default_chunk_class, base_generation_info)

    def get_request_payload(
        incoming: Any,
        *,
        stop: list[str] | None = None,
        **payload_kwargs: Any,
    ) -> dict:
        payload = request_payload(incoming, stop=stop, **payload_kwargs)
        return sanitize_tool_history(echo_reasoning(client, payload, incoming))

    def create_chat_result(response: Any, generation_info: dict | None = None) -> Any:
        return keep_reasoning_result(client, response, generation_info)

    object.__setattr__(client, "_convert_chunk_to_generation_chunk", convert_chunk)
    object.__setattr__(client, "_get_request_payload", get_request_payload)
    object.__setattr__(client, "_create_chat_result", create_chat_result)
    return client
