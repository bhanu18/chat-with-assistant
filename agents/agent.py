"""Build the LangChain agent and run one reply."""

from __future__ import annotations

import asyncio
import json
import logging
import time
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
from deepagents.middleware.skills import SkillsMiddleware
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.agents.middleware import AgentMiddleware, ModelRequest, dynamic_prompt
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError

from agents.reply import TelegramReply, render_reply
from agents.email_context import split_history
from agents.skills_backend import ReadOnlySkillsBackend
from agents.context_manager import ContextManager, ContextMiddleware, VERIFICATION_SKILL
from agents.token_budget import estimate
from configs.context import ContextConfig
from configs import GENERATION_TIMEOUT_SEC, MAX_PREDICTION_ROUNDS
from model import ChatContext
from model.retries import TurnMetrics, active_metrics
from model.telegram_quotes import GMAIL_PREFIX
from tools.clock import today_in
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
DEFAULT_CONTEXT_TOKENS = 32_768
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
_DATE_NOTE = "Today is {weekday}, {date}. Call get_current_time for the exact clock time."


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


def chat_context_note(chat_id: Any, timezone: str) -> str:
    """Chat id, timezone, and today's date. The date stays put for the calendar day."""
    weekday, date = today_in(timezone)
    return (
        f"{_CONTEXT_NOTE.format(chat_id=chat_id, timezone=timezone)}\n"
        f"{_DATE_NOTE.format(weekday=weekday, date=date)}"
    )


@dynamic_prompt
def chat_context_prompt(request: ModelRequest) -> str:
    """Add this Telegram chat, its timezone, today's date, and any set profile fields."""
    base = _system_text(request.system_message)
    ctx = request.runtime.context
    chat_id = getattr(ctx, "chat_id", None)
    fallback = getattr(ctx, "timezone", None) or CHAT_TIMEZONE
    timezone = prompt_timezone(fallback)
    note = chat_context_note(chat_id, timezone)
    extra = profile_lines()
    if extra:
        note = f"{note}\n{extra}"
    if note in base:
        return base
    return f"{base}\n\n{note}" if base else note


class _AssistantSkillsMiddleware(SkillsMiddleware):
    """ContextManager supplies the inline skill. Never advertise a separate read."""

    @property
    def name(self) -> str:
        return "SkillsMiddleware"

    def _format_skills_list(self, skills):
        return super()._format_skills_list([s for s in skills if s["name"] not in {VERIFICATION_SKILL, "email"}])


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

    def _bounded_memory(self, request: ModelRequest) -> ModelRequest:
        manager = getattr(self, "context_manager", None)
        if manager is None:
            return request
        messages = request.messages
        latest = next((m for m in reversed(messages) if m.type == "human"), None)
        words = set(str(latest.content if latest else "").casefold().split())
        contents = dict(request.state.get("memory_contents", {}))
        for path, text in contents.items():
            if estimate(text) <= manager.config.memory_budget:
                continue
            # Retain storage rules verbatim and rank subject sections, preserving headings.
            sections = text.split("\n## ")
            kept = sections[0]
            ranked = sorted(enumerate(sections[1:]), key=lambda row: -sum(w in row[1].casefold() for w in words))
            for _, section in ranked:
                heading, _, body = section.partition("\n")
                addition = "\n## " + heading + "\n"
                for line in body.splitlines():
                    if estimate(kept + addition + line) <= manager.config.memory_budget - 80:
                        addition += line + "\n"
                if addition.strip() != ("## " + heading).strip():
                    kept += addition
            contents[path] = kept + "\n[Additional facts remain in " + path + "; use read_file for relevant excerpts.]"
        return request.override(state={**request.state, "memory_contents": contents})

    def wrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        manager = getattr(self, "context_manager", None)
        request = self.modify_request(self._bounded_memory(request))
        if manager is None:
            return handler(request)
        async def invoke_sync(prepared: ModelRequest) -> Any:
            return handler(prepared)
        return asyncio.run(manager.invoke(request, invoke_sync))

    async def awrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        request = self.modify_request(self._bounded_memory(request))
        manager = getattr(self, "context_manager", None)
        return await manager.invoke(request, handler) if manager else await handler(request)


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

    def wrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        ctx = request.runtime.context
        set_active_chat(getattr(ctx, "chat_id", None))
        asyncio.run(prepare_turn(getattr(ctx, "user_id", None), bool(getattr(ctx, "private", False))))
        return handler(request)

    async def awrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
        ctx = request.runtime.context
        set_active_chat(getattr(ctx, "chat_id", None))
        await prepare_turn(getattr(ctx, "user_id", None), bool(getattr(ctx, "private", False)))
        return await handler(request)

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
    context_config: ContextConfig | None = None,
) -> Any:
    global AGENT, _API_TOKEN
    _API_TOKEN = api_token
    configure_profile(store)
    _register_local_profile()
    policy = context_config or ContextConfig(context_tokens=context_tokens)
    manager = ContextManager(policy, getattr(client, "_context_counter", None))
    summary = ContextMiddleware(manager)
    backend = memory_backend()
    prepare = _PrepareTurnMiddleware()
    memory = _FreshMemoryMiddleware(
        backend=backend,
        sources=MEMORY_SOURCES,
        add_cache_control=True,
    )
    memory.context_manager = manager
    skills = _AssistantSkillsMiddleware(backend=backend, sources=SKILL_SOURCES)
    AGENT = create_deep_agent(
        model=client,
        tools=tools,
        system_prompt=system_prompt,
        middleware=[FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=None,
                                         human_message_token_limit_before_evict=None),
                    summary, prepare, chat_context_prompt, memory, skills],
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
    *,
    run_id: str | None = None,
) -> str:
    """Run one agent turn and return the full answer. The caller does not stream it.

    The checkpointer loads this chat's earlier messages. Only the new user message is sent.
    A private chat loads that sender's facts and profile. Any other chat stays generic.
    """
    if AGENT is None:
        raise LlamaCppError("The model client is not connected.")
    started = time.monotonic()
    turn = TurnMetrics(started, started + GENERATION_TIMEOUT_SEC)
    if run_id:
        turn.turn_id = run_id
    token = active_metrics.set(turn)
    try:
        set_active_chat(chat_id)
        try:
            async with asyncio.timeout(GENERATION_TIMEOUT_SEC):
                await prepare_turn(user_id, private)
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
    except GraphRecursionError as exc:
        raise LlamaCppError("The model reached its tool-step limit. Completed operations were kept; please narrow the remaining task.") from exc
    except Exception as exc:
        raise LlamaCppError(_public_error(exc)) from exc
    finally:
        active_metrics.reset(token)
        logger.info("%s", json.dumps(turn.report()))
    answer = _final_text(result)
    if split_history(result.get("messages", []))[2]:
        return GMAIL_PREFIX + answer
    return answer
