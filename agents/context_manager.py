"""Bound each inference request after all prompt-producing middleware has run."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, NotRequired

from deepagents.middleware.summarization import SummarizationState
from deepagents.middleware._utils import append_to_system_message
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ExtendedModelResponse, ModelResponse
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage, convert_to_openai_messages
from langgraph.types import Command

from agents.history import HistoryCompactor, latest_human
from agents.email_context import EMAIL, allowed_in_mail, email_allowed, ordinary, safe_history, split_history
from agents.reply import Block, TelegramReply, render_reply
from model.retries import FINAL_LIMIT, FINAL_RESERVE, active_metrics
from agents.token_budget import ContextBudgetError, TokenCounter, clip, dump, estimate
from agents.tool_results import ToolResultProcessor, body_text
from agents.tool_selector import ToolSelector, schema, tool_name
from configs.context import ContextConfig
from model import ChatContext
from tools.code import invalid_code, rejected_calculation

logger = logging.getLogger("context.requests")
VERIFICATION_SKILL = "reasoning-verification"


class ContextState(SummarizationState):
    gmail_files: NotRequired[dict]
    discovered_tools: NotRequired[list[str]]
    compact_requested: NotRequired[bool]


class ContextManager:
    def __init__(self, config: ContextConfig, counter: TokenCounter | None = None):
        self.config = config.validate()
        self.counter = counter or TokenCounter(config)
        self.selector = ToolSelector()
        path = Path(__file__).resolve().parents[1] / "skills" / VERIFICATION_SKILL / "SKILL.md"
        self.verification = path.read_text(encoding="utf-8").partition("\n---\n")[2].strip()
        self.email_skill = (path.parents[1] / "email" / "SKILL.md").read_text(encoding="utf-8").partition("\n---\n")[2].strip()
        if not self.verification:
            raise ValueError("Missing reasoning verification skill body")
        self.history = HistoryCompactor(config)
        self.results = ToolResultProcessor(config)
        self.available_tools: list = []

    def payload(self, request: Any) -> dict:
        messages = ([request.system_message] if request.system_message else []) + list(request.messages)
        tools = [schema(t) for t in request.tools]
        if request.response_format is not None:
            tools.append(schema(TelegramReply))
        choice = "required" if request.response_format is not None else request.tool_choice
        if hasattr(request.model, "_get_request_payload"):
            return request.model._get_request_payload(messages, tools=tools, tool_choice=choice, **request.model_settings)
        payload = {"messages": convert_to_openai_messages(messages), "tools": tools, "tool_choice": choice, **request.model_settings}
        for source, dest in zip(messages, payload["messages"]):
            reasoning = source.additional_kwargs.get("reasoning_content")
            if reasoning:
                dest["reasoning_content"] = reasoning
        return payload

    def prepare(self, request: Any) -> Any:
        self.available_tools = list(request.tools)
        raw = list(request.messages)
        regular, mail, is_mail = split_history(raw)
        raw = safe_history(mail if is_mail else regular)
        latest = latest_human(raw)
        text = body_text(raw[latest].content) if raw else ""
        profile = self.config.profiles[self.selector.task_type(text)]
        settings = {k: v for k, v in request.model_settings.items()
                    if k not in {"max_tokens", "max_completion_tokens", "max_output_tokens", "temperature"}}
        settings.update(max_tokens=profile.max_tokens, temperature=profile.temperature)
        private = bool(getattr(request.runtime.context, "private", False))
        authorized = [t for t in request.tools if private or tool_name(t) != "update_profile"]
        if not email_allowed(request.runtime.context) or not is_mail:
            authorized = [t for t in authorized if tool_name(t) not in EMAIL]
        if is_mail:
            authorized = [t for t in authorized if allowed_in_mail(tool_name(t), {})]
        tools = self.selector.select_tools(text, raw, authorized, self.config.tools_budget,
                                           request.state.get("discovered_tools", []))
        messages = self.history.sanitize_historical_messages(raw)
        if not is_mail:
            messages = self.history.effective(messages, request.state.get("_summarization_event"))
        files = request.state.get("gmail_files" if is_mail else "files", {})
        messages = self.results.process(messages, files)
        if any(isinstance(m, ToolMessage) and '"artifact_id"' in body_text(m.content) for m in messages):
            # Recovery must be immediately usable, without a discovery round.
            names = {tool_name(t) for t in tools}
            tools += [t for t in authorized if tool_name(t) == "retrieve_tool_result" and tool_name(t) not in names]
        turn = active_metrics.get()
        if turn and turn.final_started is not None:
            seconds = max(0, turn.deadline - time.monotonic() - 3)
            settings["max_tokens"] = min(profile.max_tokens, FINAL_LIMIT, max(1, int(seconds * 8)))
            # Only opt in for servers known to accept llama.cpp's extension.
            if os.getenv("LLAMA_CPP_FINAL_REASONING_TOKENS", "").isdigit():
                settings["extra_body"] = {**(settings.get("extra_body") or {}),
                    "reasoning_budget_tokens": min(int(os.environ["LLAMA_CPP_FINAL_REASONING_TOKENS"]),
                                                   settings["max_tokens"] // 4)}
            guidance = ("Calculation attempts have ended. Do not restart the original reasoning process, "
                        "recompute, or call more tools. Call TelegramReply once. Briefly state only verified "
                        "findings from successful results. Identify unresolved conclusions explicitly. "
                        "Never treat a partial calculation as the final answer.")
            system = request.system_message
            if system:
                blocks = [system.content] if isinstance(system.content, str) else list(system.content)
                system = system.model_copy(update={"content": [*blocks, {"type": "text", "text": guidance}]})
            return request.override(messages=messages, tools=[], model_settings=settings,
                                    system_message=system or SystemMessage(content=guidance))
        # Finalization above uses only existing findings. For ordinary rounds add
        # the check before estimation, compaction and serialized preflight.
        system = request.system_message
        if is_mail:
            system = append_to_system_message(system, self.email_skill) if system else SystemMessage(content=self.email_skill)
            if not email_allowed(request.runtime.context):
                system = append_to_system_message(system, "Gmail is unavailable here. Ask for a private chat.")
            elif not any(tool_name(t) in EMAIL for t in tools):
                tools.extend(t for t in authorized if tool_name(t) in EMAIL)
        if raw and raw[latest].type == "human" and self.selector.needs_verification(raw[latest].text):
            system = append_to_system_message(system, self.verification)
        return request.override(messages=messages, tools=tools, model_settings=settings, system_message=system)

    async def build_context(self, request: Any, *, allow_summary: bool = True, force: bool = False) -> tuple[Any, dict, dict]:
        prepared = self.prepare(request)
        is_mail = split_history(request.messages)[2]
        budget = self.config.prompt_budget(prepared.model_settings["max_tokens"])
        count = await self.counter.count(self.payload(prepared))
        before = count.tokens
        event = None
        reasons = []
        if count.tokens >= budget * self.config.reduce_pressure:
            # Older tool results are lower priority than current task evidence.
            latest = latest_human(prepared.messages)
            older = self.results.process(prepared.messages[:latest], request.state.get("gmail_files" if is_mail else "files", {}), aggregate=1000)
            prepared = prepared.override(messages=[*older, *prepared.messages[latest:]])
            count = await self.counter.count(self.payload(prepared))
            reasons.append("historical_tool_results")
        if force or request.state.get("compact_requested") or count.tokens >= budget * self.config.compact_pressure:
            messages, event = await self.history.compact(
                prepared.messages, list(request.messages), request.model, allow_summary,
                aggressive=force or count.tokens >= budget * self.config.aggressive_pressure,
            )
            prepared = prepared.override(messages=messages)
            count = await self.counter.count(self.payload(prepared))
            if event:
                reasons.append("completed_turn_summary")
        if count.tokens > budget:
            # The summary is lower priority than the current request and active results.
            messages = list(prepared.messages)
            if messages and messages[0].additional_kwargs.get("lc_source") == "summarization":
                messages = messages[1:]
                reasons.append("summary_omitted")
            prepared = prepared.override(messages=messages)
            count = await self.counter.count(self.payload(prepared))
        self.counter.validate(self.payload(prepared), count)
        chat_id = getattr(getattr(request.runtime, "context", None), "chat_id", "unknown")
        diag = {
            "request_id": uuid.uuid4().hex, "chat": hashlib.sha256(str(chat_id).encode()).hexdigest()[:12],
            "context_limit": self.config.context_tokens, "prompt_tokens": count.tokens, "count_method": count.method,
            "prompt_budget": budget, "reserved_completion_tokens": max(self.config.reserved_completion_tokens, prepared.model_settings["max_tokens"]),
            "context_utilization": round(count.tokens / budget, 4), "initial_prompt_tokens": before,
            "system_tokens_estimated": estimate(body_text(prepared.system_message.content)) if prepared.system_message else 0,
            "memory_tokens_estimated": sum(estimate(v) for v in request.state.get("memory_contents", {}).values()),
            "user_tokens_estimated": estimate(body_text(prepared.messages[latest_human(prepared.messages)].content)) if prepared.messages else 0,
            "history_tokens_estimated": sum(estimate(body_text(m.content)) for m in prepared.messages[:latest_human(prepared.messages)]),
            "tool_schema_tokens_estimated": estimate([schema(t) for t in prepared.tools] + [schema(TelegramReply)]),
            "tool_result_tokens_estimated": sum(estimate(body_text(m.content)) for m in prepared.messages if isinstance(m, ToolMessage)),
            "registered_tools": len(request.tools) + 1, "selected_tools": len(prepared.tools) + 1,
            "compaction_triggered": event is not None, "history_messages_removed": max(0, len(request.messages) - len(prepared.messages)),
            "stored_result_artifacts": sum(path.startswith("/large_tool_results/") for path in
                                           request.state.get("gmail_files" if is_mail else "files", {})),
            "reductions": reasons,
        }
        update = {"compact_requested": False}
        if event and not is_mail:
            update["_summarization_event"] = event
        return prepared, update, diag

    async def invoke(self, request: Any, handler: Any) -> Any:
        turn = active_metrics.get()
        if turn is None or not turn.policies["run_code"].attempts:
            return await self._normal(request, handler)
        if turn.final_started is not None:
            return self._fallback(turn)
        if not turn.policies["run_code"].exhausted and time.monotonic() < turn.cutoff:
            timer = asyncio.timeout(turn.cutoff - time.monotonic())
            try:
                async with timer:
                    return await self._normal(request, handler)
            except TimeoutError:
                if not timer.expired():
                    raise
        turn.final_started = time.monotonic()
        turn.finish_reason = "retry_limit" if turn.policies["run_code"].exhausted else "deadline"
        remaining = min(FINAL_RESERVE, turn.deadline - turn.final_started - 3)
        if remaining < 8:
            return self._fallback(turn)
        try:
            async with asyncio.timeout(remaining):
                prepared, _, diag = await self.build_context(request, allow_summary=False)
                logger.info("%s", dump({**diag, "stage": "finalization", "turn_id": turn.turn_id}))
                response = await handler(prepared)
                model = response.model_response if isinstance(response, ExtendedModelResponse) else response
                calls = [c for m in model.result for c in getattr(m, "tool_calls", [])]
                if (len(calls) == 1 and calls[0]["name"] == "TelegramReply"
                        and isinstance(model.structured_response, TelegramReply)
                        and render_reply(model.structured_response)
                        and not any(getattr(m, "invalid_tool_calls", []) for m in model.result)):
                    return response
        except Exception as exc:
            logger.warning("Finalization failed: %s", type(exc).__name__)
        return self._fallback(turn)

    @staticmethod
    def _fallback(turn):
        # Return through the model node so the assistant answer is checkpointed.
        turn.fallback = True
        text = ("I couldn't verify the final calculation. Please split the problem into smaller "
                "calculations or simplify the expression.")
        return ModelResponse(result=[AIMessage(content=text)],
                             structured_response=TelegramReply(blocks=[Block(text=text)]))

    async def _normal(self, request, handler):
        started = time.monotonic()
        prepared, update, diag = await self.build_context(request)
        logger.info("%s", dump(diag))
        try:
            response = await handler(prepared)
        except Exception as exc:
            text = str(exc).lower()
            overflow = isinstance(exc, ContextBudgetError) or any(term in text for term in ("exceed_context_size", "context_length_exceeded", "exceeds the available context", "maximum context length"))
            if not overflow:
                raise
            logger.warning("%s", dump({"request_id": diag["request_id"], "context_overflow": True}))
            reduced, update, retry_diag = await self.build_context(request, force=True)
            previous_count = await self.counter.count(self.payload(prepared))
            next_count = await self.counter.count(self.payload(reduced))
            if next_count.tokens >= previous_count.tokens:
                raise ContextBudgetError("Context could not be reduced safely. Please narrow the request.") from exc
            retry_diag["overflow_retry"] = 1
            logger.info("%s", dump(retry_diag))
            response = await handler(reduced)
        model_response = response.model_response if isinstance(response, ExtendedModelResponse) else response
        for message in model_response.result:
            calls = getattr(message, "tool_calls", [])
            if any(c["name"] == "TelegramReply" for c in calls) and any(c["name"] != "TelegramReply" for c in calls):
                raise ContextBudgetError("The model mixed a final reply with unfinished tool calls. Please retry; those tools were not executed.")
        logger.info("%s", dump({"request_id": diag["request_id"], "model_round_ms": round((time.monotonic() - started) * 1000)}))
        if isinstance(response, ExtendedModelResponse):
            prior = dict(response.command.update or {}) if response.command else {}
            return ExtendedModelResponse(model_response=model_response, command=Command(update={**prior, **update}))
        return ExtendedModelResponse(model_response=response, command=Command(update=update))


class ContextMiddleware(AgentMiddleware):
    """Replace stock summarization; final enforcement is called after memory injection."""

    state_schema = ContextState

    @property
    def name(self) -> str:
        return "SummarizationMiddleware"

    def __init__(self, manager: ContextManager):
        self.manager = manager

        @tool
        def discover_tools(query: str, runtime: ToolRuntime[ChatContext]) -> Command:
            """Find additional configured tools by capability or exact name, for the next model round."""
            authorized = [t for t in manager.available_tools if runtime.context.private or tool_name(t) != "update_profile"]
            if not email_allowed(runtime.context):
                authorized = [t for t in authorized if tool_name(t) not in EMAIL]
            if split_history(runtime.state.get("messages", []))[2]:
                authorized = [t for t in authorized if allowed_in_mail(tool_name(t), {})]
            turn = active_metrics.get()
            if turn and turn.policies["run_code"].exhausted:
                authorized = [t for t in authorized if tool_name(t) != "run_code"]
            names = manager.selector.discover_tools(query, authorized)
            selected = sorted(set(runtime.state.get("discovered_tools", [])) | set(names))
            return Command(update={"discovered_tools": selected, "messages": [ToolMessage(
                content=dump({"tools": names, "note": "Available next round; permissions still apply."}), tool_call_id=runtime.tool_call_id)]})

        @tool
        def retrieve_tool_result(artifact_id: str, runtime: ToolRuntime[ChatContext], query: str = "", offset: int = 0, limit: int = 30, character_offset: int = 0) -> str:
            """Read a bounded exact excerpt from this chat's saved tool result. Offsets are zero-based."""
            key = "gmail_files" if split_history(runtime.state.get("messages", []))[2] else "files"
            return dump(manager.results.retrieve_excerpt(runtime.state.get(key, {}), artifact_id, query, offset, limit,
                                                         character_offset=character_offset))

        @tool
        def search_conversation_history(query: str, runtime: ToolRuntime[ChatContext], limit: int = 5, max_tokens: int = 2000) -> str:
            """Search only this chat's earlier conversation and return bounded excerpts with message IDs."""
            return dump(manager.history.retrieve_relevant_history(
                {"messages": ordinary(runtime.state.get("messages", []))}, query, limit, max_tokens))

        @tool
        def compact_conversation(runtime: ToolRuntime[ChatContext]) -> Command:
            """Request safe compaction of completed turns before the next inference call."""
            return Command(update={"compact_requested": True, "messages": [ToolMessage(
                content="Completed history will be compacted before the next model call.", tool_call_id=runtime.tool_call_id)]})

        self.tools = [discover_tools, retrieve_tool_result, search_conversation_history, compact_conversation]

    def before_agent(self, state: dict, runtime: Any) -> dict:
        return {"discovered_tools": [], "compact_requested": False}

    async def abefore_agent(self, state: dict, runtime: Any) -> dict:
        return self.before_agent(state, runtime)

    def before_model(self, state: dict, runtime: Any) -> dict | None:
        regular, mail, is_mail = split_history(state.get("messages", []))
        key = "gmail_files" if is_mail else "files"
        existing = state.get(key, {})
        files = self.manager.results.artifacts(mail if is_mail else regular, existing)
        if files:
            return {key: {**existing, **files} if is_mail else files}
        return None

    async def abefore_model(self, state: dict, runtime: Any) -> dict | None:
        return self.before_model(state, runtime)

    def _bounded_call(self, request: Any) -> Any:
        call = request.tool_call
        name = call["name"]
        args = dict(call.get("args", {}))
        # Archive reads cannot load whole histories even if the model ignores instructions.
        path = "/" + str(args.get("file_path", args.get("path", ""))).replace("\\", "/").lstrip("/")
        if name == "read_file" and path.startswith(("/conversation_history/", "/large_tool_results/")):
            args["offset"] = max(0, int(args.get("offset") or 0))
            args["limit"] = max(1, min(int(args.get("limit") or 30), 100))
            return request.override(tool_call={**call, "args": args})
        return request

    @staticmethod
    async def _validate_calculator(request):
        call = request.tool_call
        if call["name"] != "run_code" or not invalid_code(call["args"].get("code")):
            return None
        result = await rejected_calculation(**call["args"])
        return ToolMessage(name="run_code", tool_call_id=call["id"], content=dump(result), status="error")

    @staticmethod
    def _email_guard(request):
        call = request.tool_call
        name = call["name"]
        messages = request.runtime.state.get("messages", [])
        # Only the user's request and earlier rounds establish email intent.
        if messages and messages[-1].type == "ai":
            messages = messages[:-1]
        is_mail = split_history(messages)[2]
        if ((name in EMAIL and (not is_mail or not email_allowed(request.runtime.context)))
                or (is_mail and not allowed_in_mail(name, call.get("args", {})))):
            return ToolMessage(name=name, tool_call_id=call["id"], status="error",
                               content=dump({"ok": False, "error": "This action is unavailable. Request Gmail in a private chat."}))
        return None

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        if denied := self._email_guard(request):
            return denied
        from tools.profile import prepare_turn
        from tools.reminders import set_active_chat
        ctx = request.runtime.context
        set_active_chat(getattr(ctx, "chat_id", None))
        asyncio.run(prepare_turn(getattr(ctx, "user_id", None), bool(getattr(ctx, "private", False))))
        if request.tool_call["name"] == "run_code":
            rejected = asyncio.run(self._validate_calculator(request))
            if rejected is not None:
                return rejected
        return handler(self._bounded_call(request))

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        if denied := self._email_guard(request):
            return denied
        from tools.profile import prepare_turn
        from tools.reminders import set_active_chat
        ctx = request.runtime.context
        set_active_chat(getattr(ctx, "chat_id", None))
        await prepare_turn(getattr(ctx, "user_id", None), bool(getattr(ctx, "private", False)))
        rejected = await self._validate_calculator(request)
        if rejected is not None:
            return rejected
        return await handler(self._bounded_call(request))
