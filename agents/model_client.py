"""Chat client for LM Studio that keeps Qwen's think step on tool turns."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextvars import ContextVar
from typing import Any

import httpx

from model.retries import active_metrics
from agents.tool_sequences import matched_sequences

from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)
INVALID_TOOL_NOTE = "[An earlier tool call had invalid arguments and was not executed.]"
_REQUEST_TRACE: ContextVar[tuple[str, float] | None] = ContextVar("model_request_trace", default=None)


def sanitize_tool_history(payload: dict) -> dict:
    """Do not replay malformed arguments to a server that parses tool history.

    This only filters already-serialized history. It never invents arguments or
    executes a repaired call. Valid calls and their reasoning remain unchanged.
    """
    messages = payload.get("messages", [])
    accepted = set()
    for index, valid, results in matched_sequences(messages, wire=True):
        accepted.update(results)
        message = messages[index]
        if not message.get("tool_calls"):
            continue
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
    if "messages" in payload:
        payload["messages"] = [m for i, m in enumerate(messages) if m.get("role") != "tool" or i in accepted]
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
    policy = kwargs.pop("context_config", None)
    counter = None
    if policy is not None:
        from agents.token_budget import TokenCounter, dump
        counter = TokenCounter(policy, str(kwargs.get("base_url", "")), str(kwargs.get("api_key", "")))

        async def before_send(request: httpx.Request) -> None:
            if request.url.path.endswith("/chat/completions"):
                payload = json.loads(request.content)
                count = await counter.count(payload)
                counter.validate(payload, count)
                if turn := active_metrics.get():
                    turn.inference_calls += 1
                request.extensions["context_started"] = time.monotonic()
                request.extensions["context_request_id"] = uuid.uuid4().hex
                _REQUEST_TRACE.set((request.extensions["context_request_id"], request.extensions["context_started"]))
                logger.info("%s", dump({"request_id": request.extensions["context_request_id"],
                            "stage": "serialized_preflight", "prompt_tokens": count.tokens, "count_method": count.method}))

        def before_send_sync(request: httpx.Request) -> None:
            if request.url.path.endswith("/chat/completions"):
                payload = json.loads(request.content)
                count = counter.count_sync(payload)
                counter.validate(payload, count)
                if turn := active_metrics.get():
                    turn.inference_calls += 1
                request.extensions["context_started"] = time.monotonic()
                request.extensions["context_request_id"] = uuid.uuid4().hex
                _REQUEST_TRACE.set((request.extensions["context_request_id"], request.extensions["context_started"]))
                logger.info("%s", dump({"request_id": request.extensions["context_request_id"],
                            "stage": "serialized_preflight", "prompt_tokens": count.tokens, "count_method": count.method}))

        kwargs["http_async_client"] = httpx.AsyncClient(event_hooks={"request": [before_send]})
        kwargs["http_client"] = httpx.Client(event_hooks={"request": [before_send_sync]})
    client = ChatOpenAI(**kwargs)
    if counter is not None:
        object.__setattr__(client, "_context_counter", counter)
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
        result = keep_reasoning_result(client, response, generation_info)
        if policy is not None:
            raw = response if isinstance(response, dict) else response.model_dump()
            usage = raw.get("usage") or {}
            timings = raw.get("timings") or {}
            trace = _REQUEST_TRACE.get()
            logger.info("%s", dump({"stage": "inference_usage", "request_id": trace[0] if trace else None,
                        "inference_ms": round((time.monotonic() - trace[1]) * 1000) if trace else None,
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "prompt_tokens_per_second": timings.get("prompt_per_second"),
                        "generation_tokens_per_second": timings.get("predicted_per_second")}))
        return result

    object.__setattr__(client, "_convert_chunk_to_generation_chunk", convert_chunk)
    object.__setattr__(client, "_get_request_payload", get_request_payload)
    object.__setattr__(client, "_create_chat_result", create_chat_result)
    return client
