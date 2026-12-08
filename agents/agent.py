"""Build the LangChain agent and run one reply."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    MemoryMiddleware,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import CompositeBackend, StateBackend
from deepagents.backends.utils import create_file_data
from deepagents.middleware.skills import SkillsMiddleware
from deepagents.middleware.summarization import (
    SummarizationMiddleware,
    SummarizationToolMiddleware,
)
from langchain.agents.middleware import AgentMiddleware, ModelRequest, dynamic_prompt
from langchain.agents.structured_output import ToolStrategy
from langchain.messages import RemoveMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from agents.reply import TelegramReply, render_reply
from agents.orchestration import INVALID_TOOL_NOTE
from agents.skills_backend import ReadOnlySkillsBackend
from configs import GENERATION_TIMEOUT_SEC, MAX_PREDICTION_ROUNDS
from model import ChatContext
from tools.memory import PersonalMemoryBackend, memory_namespace
from tools.profile import (
    configure_profile,
    prepare_turn,
    profile_lines,
    prompt_timezone,
)
from tools.reminders import set_active_chat
from tools.turn import clear_turn

_API_TOKEN = ""
AGENT: Any = None
CHAT_TIMEZONE = "Asia/Bangkok"
SUMMARY_TOKEN_TRIGGER = 6_000
SUMMARY_KEEP_TOKENS = 2_500
DEFAULT_CONTEXT_TOKENS = 32_768
MAX_TOOL_RESULT_CHARS = 8_000
TOOL_PREVIEW_CHARS = 6_000
logger = logging.getLogger(__name__)
MEMORY_SOURCES = ["/memories/AGENTS.md"]
_SKILLS_DIR = Path(__file__).resolve().parents[1] / "skills"
SKILL_SOURCES = [("/skills/", "Assistant")]
_PROFILE_READY = False
_IMAGE_NOTE = "[Image omitted from earlier in this chat.]"
_VIDEO_NOTE = "[Video omitted from earlier in this chat.]"
_IMAGE_KINDS = {"image", "image_url"}
_VIDEO_KINDS = {"video", "video_url"}
_CONTEXT_NOTE = "This Telegram chat id is {chat_id}. State every time in {timezone}."


class LlamaCppError(RuntimeError):
    pass


def _public_error(exc: BaseException) -> str:
    text = str(exc).strip() or exc.__class__.__name__
    if _API_TOKEN and _API_TOKEN in text:
        text = text.replace(_API_TOKEN, "[token]")
    return text[:500]


def _assistant_text(message: AIMessage) -> str:
    text = message.text if isinstance(message.text, str) else ""
    if not text and isinstance(message.content, str):
        text = message.content
    return text.strip()


def _final_text(result: Any) -> str:
    """The structured reply, or the last assistant message if the model skipped it.

    An earlier tool-call draft is not the reply.
    """
    structured = _structured_reply(result)
    if structured is not None:
        return structured
    messages = result.get("messages") if isinstance(result, dict) else None
    if not isinstance(messages, list):
        raise LlamaCppError("The model returned no answer. Please try again.")
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = _assistant_text(message)
            if text:
                return text
            metadata = message.response_metadata
            reason = metadata.get("finish_reason") or metadata.get("normalized_finish_reason")
            usage = metadata.get("token_usage", {})
            logger.warning("Model returned no answer: finish=%s prompt_tokens=%s completion_tokens=%s",
                           reason, usage.get("prompt_tokens"), usage.get("completion_tokens"))
            if reason in {"length", "max_tokens"}:
                raise LlamaCppError(
                    "The model reached its token limit before producing an answer. "
                    "Please narrow the request or ask for a smaller part of the file."
                )
            raise LlamaCppError("The model returned no answer. Please try again.")
    raise LlamaCppError("The model returned no answer. Please try again.")


def _structured_reply(result: Any) -> str | None:
    if not isinstance(result, dict):
        return None
    structured = result.get("structured_response")
    if isinstance(structured, TelegramReply):
        return render_reply(structured) or None
    if isinstance(structured, dict):
        try:
            return render_reply(TelegramReply.model_validate(structured)) or None
        except Exception:
            return None
    return None


def _listed_model(item: Any) -> dict[str, Any]:
    extra = getattr(item, "__pydantic_extra__", None) or getattr(item, "model_extra", None) or {}
    raw_aliases = extra.get("aliases") if isinstance(extra, dict) else None
    aliases = [
        alias for alias in raw_aliases
        if isinstance(alias, str) and alias
    ] if isinstance(raw_aliases, list) else []
    return {"id": str(getattr(item, "id", "")), "aliases": aliases}


def _appears_in(requested: str, model: dict[str, Any]) -> bool:
    names = [model["id"], *model["aliases"]]
    if requested and any(requested in name for name in names):
        return True
    quant = requested.split(":", 1)[1] if ":" in requested else ""
    return bool(quant) and any(quant in name for name in names)


def _format_available(listed: list[dict[str, Any]]) -> str:
    if not listed:
        return "(none)"
    parts: list[str] = []
    for model in listed:
        if model["aliases"]:
            parts.append(f"{model['id']} (aliases: {', '.join(model['aliases'])})")
        else:
            parts.append(model["id"])
    return "; ".join(parts)


def resolve_served_model(requested: str, listed: list[dict[str, Any]]) -> str:
    """Pick the id the server will accept.

    An exact id or alias wins. One loaded model is accepted when the configured
    name, or the quant after ``:``, appears in that id or an alias. llama.cpp
    lists a GGUF path; LM Studio lists the name in ``LLAMA_CPP_MODEL``.
    """
    for model in listed:
        if requested == model["id"] or requested in model["aliases"]:
            return model["id"]
    if len(listed) == 1 and _appears_in(requested, listed[0]):
        return listed[0]["id"]
    raise SystemExit(
        f"LLAMA_CPP_MODEL {requested!r} is not being served. "
        f"Available: {_format_available(listed)}."
    )


def ensure_model_available(
    client: ChatOpenAI,
    *,
    base_url: str,
    model: str,
    api_token: str,
) -> str:
    global _API_TOKEN
    _API_TOKEN = api_token
    try:
        listed = [_listed_model(item) for item in client.root_client.models.list()]
    except Exception as exc:
        raise SystemExit(
            "Cannot reach the model server at "
            f"{base_url}: {_public_error(exc)}"
        ) from exc
    return resolve_served_model(model, listed)


def _block_kind(block: Any) -> str:
    if isinstance(block, dict):
        kind = block.get("type")
        if isinstance(kind, str) and kind:
            return kind
        if "image_url" in block:
            return "image_url"
        if "video_url" in block:
            return "video_url"
        return ""
    kind = getattr(block, "type", "")
    return kind if isinstance(kind, str) else ""


def _media_note(kind: str) -> str | None:
    if kind in _IMAGE_KINDS:
        return _IMAGE_NOTE
    if kind in _VIDEO_KINDS:
        return _VIDEO_NOTE
    return None


def _strip_media(message: BaseMessage) -> BaseMessage:
    """Replace image and video blocks with a one-line placeholder."""
    content = message.content
    if not isinstance(content, list):
        return message
    kept: list[Any] = []
    notes: list[str] = []
    for block in content:
        note = _media_note(_block_kind(block))
        if note is None:
            kept.append(block)
            continue
        if note not in notes:
            notes.append(note)
    if not notes:
        return message
    kept.append({"type": "text", "text": " ".join(notes)})
    return message.model_copy(update={"content": kept})


def _latest_human_index(messages: list[BaseMessage]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].type == "human":
            return index
    return None


def _same_messages(left: list[BaseMessage], right: list[BaseMessage]) -> bool:
    if len(left) != len(right):
        return False
    return all(a is b or a == b for a, b in zip(left, right))


def strip_history_media(messages: list[BaseMessage]) -> list[BaseMessage] | None:
    """Replace image and video blocks on every message except the latest human one.

    None means nothing changed. The current turn's photo or video stays attached.
    """
    if not messages:
        return None
    latest = _latest_human_index(messages)
    prepared = [
        message if latest is not None and index == latest else _strip_media(message)
        for index, message in enumerate(messages)
    ]
    if _same_messages(prepared, messages):
        return None
    return prepared


def _media_state_update(state: dict[str, Any]) -> dict[str, Any] | None:
    kept = strip_history_media(list(state.get("messages") or []))
    if kept is None:
        return None
    return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *kept]}


def prepare_model_state(state: dict[str, Any]) -> dict[str, Any] | None:
    """Persist bounded tool previews before summarization, including built-in tools.

    Keep full results in thread-local scratch files. Message IDs and tool-call
    IDs remain unchanged so tool pairing and summary cutoffs stay valid.
    """
    messages = list(state.get("messages") or [])
    prepared = strip_history_media(messages) or list(messages)
    files = {}
    invalid_ids = set()
    for index, message in enumerate(prepared):
        if isinstance(message, AIMessage) and message.invalid_tool_calls:
            invalid_ids.update(call["id"] for call in message.invalid_tool_calls if call.get("id"))
            extra = dict(message.additional_kwargs)
            extra.pop("tool_calls", None)
            content = message.content
            repaired_content = (
                [*content, {"type": "text", "text": INVALID_TOOL_NOTE}]
                if isinstance(content, list)
                else (content + "\n" + INVALID_TOOL_NOTE).strip()
            )
            prepared[index] = message.model_copy(update={
                "content": repaired_content, "invalid_tool_calls": [], "additional_kwargs": extra,
            })
            logger.warning("Removed %d invalid tool call(s) from checkpoint history", len(message.invalid_tool_calls))
            continue
        if not isinstance(message, ToolMessage):
            continue
        body = message.content if isinstance(message.content, str) else json.dumps(
            message.content, ensure_ascii=False, default=str
        )
        if len(body) <= MAX_TOOL_RESULT_CHARS:
            continue
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        path = f"/large_tool_results/local_{digest}.txt"
        if path not in (state.get("files") or {}):
            files[path] = create_file_data(body)
        preview = (
            body[:TOOL_PREVIEW_CHARS]
            + f"\n\n[Result shortened from {len(body)} characters. Full result saved at {path}. "
              "Use grep to find relevant passages, then read_file with a small offset/limit "
              "(for example 10 lines). Do not reread the entire file.]"
        )
        prepared[index] = message.model_copy(update={"content": preview})
        logger.info("Offloaded oversized tool result: tool=%s chars=%d preview_chars=%d",
                    message.name, len(body), len(preview))
    prepared = [m for m in prepared if not (isinstance(m, ToolMessage) and m.tool_call_id in invalid_ids)]
    if _same_messages(prepared, messages):
        return None
    update = {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *prepared]}
    if files:
        update["files"] = files
    return update


def local_token_count(messages: Any, *, tools: Any = None) -> int:
    """Conservative estimate including Qwen reasoning echoed in API requests."""
    messages = list(messages)
    count = count_tokens_approximately(messages, tools=tools, chars_per_token=2.5)
    reasoning_chars = sum(
        len(str(getattr(m, "additional_kwargs", {}).get("reasoning_content", "")).encode("utf-8"))
        for m in messages
    )
    return count + math.ceil(reasoning_chars / 2.5)


def _system_text(message: Any) -> str:
    if message is None:
        return ""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return str(content or "")


@dynamic_prompt
def chat_context_prompt(request: ModelRequest) -> str:
    """Add this Telegram chat, its timezone, and any set profile fields."""
    base = _system_text(request.system_message)
    ctx = request.runtime.context
    chat_id = getattr(ctx, "chat_id", None)
    fallback = getattr(ctx, "timezone", None) or CHAT_TIMEZONE
    timezone = prompt_timezone(fallback)
    note = _CONTEXT_NOTE.format(chat_id=chat_id, timezone=timezone)
    extra = profile_lines()
    if extra:
        note = f"{note}\n{extra}"
    if note in base:
        return base
    return f"{base}\n\n{note}" if base else note


class _LocalSummarizationMiddleware(SummarizationMiddleware):
    """Summarize early for a local model, and drop stale images before that summary."""

    def __init__(self, model: BaseChatModel, context_tokens: int = DEFAULT_CONTEXT_TOKENS) -> None:
        self.context_tokens = context_tokens
        super().__init__(
            model=model,
            backend=StateBackend(),
            trigger=("tokens", SUMMARY_TOKEN_TRIGGER),
            keep=("tokens", SUMMARY_KEEP_TOKENS),
            token_counter=local_token_count,
        )

    def _input_budget(self, request: ModelRequest) -> int:
        # Local GGUF models often have no profile. Without an explicit budget,
        # the base middleware will summarize but send oversized trailing results.
        limits = [self.context_tokens]
        profile = request.model.profile
        if isinstance(profile, dict) and isinstance(profile.get("max_input_tokens"), int):
            limits.append(profile["max_input_tokens"])
        output = max(
            [2048] + [v for key in ("max_tokens", "max_completion_tokens", "max_output_tokens")
                      if isinstance(v := request.model_settings.get(key, getattr(request.model, key, None)), int)]
        )
        return max(0, int(min(limits) * 0.85) - output)

    @property
    def name(self) -> str:
        return "SummarizationMiddleware"

    def before_model(self, state: dict[str, Any], runtime: Any) -> dict[str, Any] | None:
        del runtime
        return prepare_model_state(state)

    async def abefore_model(self, state: dict[str, Any], runtime: Any) -> dict[str, Any] | None:
        del runtime
        return prepare_model_state(state)

    def _without_stale_media(self, request: ModelRequest) -> ModelRequest:
        stripped = strip_history_media(list(request.messages))
        if stripped is None:
            return request
        return request.override(messages=stripped)

    def wrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        return super().wrap_model_call(self._without_stale_media(request), handler)

    async def awrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        return await super().awrap_model_call(self._without_stale_media(request), handler)


class _FreshMemoryMiddleware(MemoryMiddleware):
    """Re-read AGENTS.md on every turn.

    The stock middleware skips the read when the checkpoint already holds a copy,
    so an edit would not reach the next message in the same Telegram chat.
    """

    @property
    def name(self) -> str:
        return "MemoryMiddleware"

    @staticmethod
    def _without_snapshot(state: Any) -> dict[str, Any]:
        return {key: value for key, value in dict(state).items() if key != "memory_contents"}

    def before_agent(self, state: Any, runtime: Any, config: RunnableConfig) -> Any:
        return super().before_agent(self._without_snapshot(state), runtime, config)

    async def abefore_agent(self, state: Any, runtime: Any, config: RunnableConfig) -> Any:
        return await super().abefore_agent(self._without_snapshot(state), runtime, config)


class _PrepareTurnMiddleware(AgentMiddleware):
    """Load this sender's profile before memory is read, and drop it when the turn ends."""

    def before_agent(self, state: dict[str, Any], runtime: Any) -> dict[str, Any] | None:
        del state
        ctx = getattr(runtime, "context", None)
        user_id = getattr(ctx, "user_id", None)
        private = bool(getattr(ctx, "private", False))
        asyncio.run(prepare_turn(user_id if isinstance(user_id, int) else None, private))
        return None

    async def abefore_agent(self, state: dict[str, Any], runtime: Any) -> dict[str, Any] | None:
        del state
        ctx = getattr(runtime, "context", None)
        user_id = getattr(ctx, "user_id", None)
        private = bool(getattr(ctx, "private", False))
        await prepare_turn(user_id if isinstance(user_id, int) else None, private)
        return None

    def after_agent(self, state: dict[str, Any], runtime: Any) -> dict[str, Any] | None:
        del state, runtime
        clear_turn()
        return None

    async def aafter_agent(self, state: dict[str, Any], runtime: Any) -> dict[str, Any] | None:
        del state, runtime
        clear_turn()
        return None


def _register_local_profile() -> None:
    """Drop the host shell and the general-purpose subagent for this OpenAI-compatible client."""
    global _PROFILE_READY
    if _PROFILE_READY:
        return
    register_harness_profile(
        "openai",
        HarnessProfile(
            excluded_tools=frozenset({"task", "execute"}),
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )
    _PROFILE_READY = True


def memory_backend() -> CompositeBackend:
    """Thread scratch stays in state. /memories/ is per Telegram user. /skills/ is on disk."""
    return CompositeBackend(
        default=StateBackend(),
        routes={
            "/memories/": PersonalMemoryBackend(namespace=memory_namespace),
            "/skills/": ReadOnlySkillsBackend(root_dir=_SKILLS_DIR, virtual_mode=True),
        },
    )


def build_agent(
    client: BaseChatModel,
    tools: list[Callable[..., Any]],
    system_prompt: str,
    *,
    api_token: str,
    checkpointer: Any,
    store: Any,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
) -> Any:
    global AGENT, _API_TOKEN
    _API_TOKEN = api_token
    configure_profile(store)
    _register_local_profile()
    summary = _LocalSummarizationMiddleware(client, context_tokens=context_tokens)
    backend = memory_backend()
    prepare = _PrepareTurnMiddleware()
    memory = _FreshMemoryMiddleware(
        backend=backend,
        sources=MEMORY_SOURCES,
        add_cache_control=True,
    )
    skills = SkillsMiddleware(backend=backend, sources=SKILL_SOURCES)
    AGENT = create_deep_agent(
        model=client,
        tools=tools,
        system_prompt=system_prompt,
        middleware=[summary, SummarizationToolMiddleware(summary), chat_context_prompt, prepare, memory, skills],
        memory=MEMORY_SOURCES,
        backend=backend,
        context_schema=ChatContext,
        checkpointer=checkpointer,
        store=store,
        response_format=ToolStrategy(TelegramReply, handle_errors=True),
    )
    return AGENT


def prediction_recursion_limit(agent: Any) -> int:
    """Supersteps for MAX_PREDICTION_ROUNDS lookups, then one TelegramReply.

    before_agent runs once. Each model pass runs every before_model node and
    the model. Each lookup also runs the tools node. The reply is produced
    inside the model node, then after_agent runs once. One more step lets the
    loop notice that no node is left. Without it, LangGraph raises after the
    last node has already run.
    """
    names = [str(node) for node in agent.get_graph().nodes]
    before_agent = sum(name.endswith(".before_agent") for name in names)
    before_model = sum(name.endswith(".before_model") for name in names)
    after_agent = sum(name.endswith(".after_agent") for name in names)
    model_passes = MAX_PREDICTION_ROUNDS + 1
    nodes = (
        before_agent
        + model_passes * (before_model + 1)
        + MAX_PREDICTION_ROUNDS
        + after_agent
    )
    return nodes + 1


async def complete_chat(
    content: str | list[dict[str, Any]],
    chat_id: int,
    user_id: int | None = None,
    private: bool = False,
) -> str:
    """Run one agent turn and return the full answer. The caller does not stream it.

    The checkpointer loads this chat's earlier messages. Only the new user message is sent.
    A private chat loads that sender's facts and profile. Any other chat stays generic.
    """
    if AGENT is None:
        raise LlamaCppError("The model client is not connected.")
    try:
        set_active_chat(chat_id)
        try:
            await prepare_turn(user_id, private)
            async with asyncio.timeout(GENERATION_TIMEOUT_SEC):
                result = await AGENT.ainvoke(
                    {"messages": [{"role": "user", "content": content}]},
                    config={
                        "recursion_limit": prediction_recursion_limit(AGENT),
                        "configurable": {"thread_id": str(chat_id)},
                    },
                    context=ChatContext(
                        chat_id=chat_id,
                        timezone=CHAT_TIMEZONE,
                        user_id=user_id,
                        private=private,
                    ),
                )
        finally:
            set_active_chat(None)
            clear_turn()
    except TimeoutError as exc:
        raise LlamaCppError("The model took too long to answer.") from exc
    except LlamaCppError:
        raise
    except Exception as exc:
        raise LlamaCppError(_public_error(exc)) from exc
    return _final_text(result)
