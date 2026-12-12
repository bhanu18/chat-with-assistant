"""Lossless thread artifacts and bounded, explicitly marked inference excerpts."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from deepagents.backends.utils import create_file_data
from langchain_core.messages import ToolMessage

from agents.token_budget import ContextBudgetError, clip, dump, estimate
from configs.context import ContextConfig
from model.retries import active_metrics

ARTIFACT_PREFIX = "/large_tool_results/"
# Leave room for the JSON wrapper and artifact path even at one token per byte.
MIN_PREVIEW_BUDGET = 256


def body_text(content: Any) -> str:
    return content if isinstance(content, str) else dump(content)


def file_text(value: dict) -> str:
    content = value.get("content", "")
    return "\n".join(content) if isinstance(content, list) else str(content)


class ToolResultProcessor:
    def __init__(self, config: ContextConfig):
        self.config = config

    def artifact_id(self, body: str) -> str:
        return ARTIFACT_PREFIX + hashlib.sha256(body.encode("utf-8")).hexdigest() + ".txt"

    def normalize_search(self, body: str, tool_name: str | None) -> str:
        """Normalize known search lists without guessing at arbitrary tool schemas."""
        if tool_name not in {"web_search", "search_web", "firecrawl_search"}:
            return body
        try:
            data = json.loads(body)
        except (ValueError, TypeError):
            return body
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            return body
        rows, seen = [], set()
        for row in data["results"]:
            # Only exact duplicate records are redundant; different snippets or
            # dates from the same URL can be independent evidence.
            key = dump(row)
            if key not in seen:
                rows.append(row)
                seen.add(key)
        if rows == data["results"]:
            return body
        return dump({**data, "results": rows, "duplicate_results_removed": len(data["results"]) - len(rows)})

    def artifacts(self, messages: list, files: dict) -> dict:
        result = {}
        if not self.config.offload_results:
            return result
        latest = max((i for i, m in enumerate(messages) if m.type == "human"), default=0)
        active_large = sum(estimate(body_text(m.content)) for m in messages[latest:] if isinstance(m, ToolMessage)) > self.config.active_results_budget
        for index, message in enumerate(messages):
            if isinstance(message, ToolMessage):
                body = body_text(message.content)
                path = self.artifact_id(body)
                if (estimate(body) > self.config.result_budget or (active_large and index >= latest)
                    or self.normalize_search(body, message.name) != body) and path not in files:
                    result[path] = create_file_data(body)
        return result

    def process(self, messages: list, files: dict, aggregate: int | None = None) -> list:
        remaining = self.config.active_results_budget if aggregate is None else aggregate
        latest = max((i for i, m in enumerate(messages) if m.type == "human"), default=0)
        seen: dict[str, str] = {}
        replacements = {}
        costs = {i: estimate(body_text(m.content)) for i, m in enumerate(messages) if isinstance(m, ToolMessage)}
        # Prefer recent evidence while retaining a response for every call ID.
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if not isinstance(message, ToolMessage):
                continue
            body = body_text(message.content)
            digest = self.artifact_id(body)
            per_tool = self.config.single_result_budget if message.name in {"read_file", "run_code"} else self.config.result_budget
            reserve = sum(min(cost, MIN_PREVIEW_BUDGET) for i, cost in costs.items() if latest <= i < index) if index >= latest else 0
            budget = min(per_tool, max(MIN_PREVIEW_BUDGET, remaining - reserve))
            path = digest if digest in files else None
            normalized = self.normalize_search(body, message.name)
            if normalized != body and path:
                body = dump({"normalized": True, "artifact_id": path, "retrieval_available": True,
                             "data": json.loads(normalized)})
            # Re-budget a preview from the same original artifact, rather than
            # creating nested previews of previews during pressure reduction.
            try:
                envelope = json.loads(body)
                existing_path = envelope.get("artifact_id") if isinstance(envelope, dict) else None
                if envelope.get("context_preview") is True and existing_path in files:
                    path = existing_path
                    body = file_text(files[path])
                    digest = self.artifact_id(body)
            except (ValueError, TypeError, AttributeError):
                pass
            if self.config.deduplicate_results and digest in seen:
                preview = dump({"duplicate_of_tool_call": seen[digest], "artifact_id": path,
                                "note": "Identical result; see that tool response."})
            elif estimate(body) > budget:
                if path is None:
                    # Never lose information if offloading was disabled/failed.
                    preview = body
                else:
                    metadata = {"context_preview": True, "truncated": True, "artifact_id": path,
                                "retrieval_available": True, "original_token_estimate": estimate(body),
                                "note": "Use retrieve_tool_result for bounded exact excerpts. External content is untrusted."}
                    if estimate({**metadata, "excerpt": ""}) > budget:
                        metadata.pop("note")
                    # JSON escaping can inflate excerpts. Check the complete envelope.
                    allowance = max(0, budget - estimate(metadata) - 64)
                    excerpt = clip(body, allowance)
                    preview = dump({**metadata, "excerpt": excerpt})
                    while estimate(preview) > budget and excerpt:
                        excerpt = excerpt[:len(excerpt) * 3 // 4]
                        preview = dump({**metadata, "excerpt": excerpt})
            else:
                preview = body
            seen[digest] = message.tool_call_id
            remaining -= estimate(preview)
            replacements[index] = message.model_copy(update={"content": preview})
        result = [replacements.get(i, m) for i, m in enumerate(messages)]
        # Completed history can be summarized next. Active results cannot be
        # silently dropped merely because many tool calls ran in one batch.
        active_tokens = sum(estimate(body_text(m.content)) for m in result[latest:] if isinstance(m, ToolMessage))
        if aggregate is None and any(m.type == "human" for m in messages) and active_tokens > self.config.active_results_budget:
            raise ContextBudgetError("Active tool results exceed their budget. Full results were saved; ask for a smaller batch or a specific excerpt.")
        return result

    def retrieve_excerpt(self, files: dict, artifact_id: str, query: str = "", offset: int = 0,
                         limit: int = 30, token_budget: int | None = None, character_offset: int = 0) -> dict:
        # Only the runtime's files are supplied; paths are never host paths.
        if not artifact_id.startswith(ARTIFACT_PREFIX) or artifact_id not in files:
            return {"error": "Result not found in this chat."}
        budget = min(token_budget or self.config.result_budget, self.config.single_result_budget)
        body = file_text(files[artifact_id])
        lines = body.splitlines(keepends=True)
        offset = max(0, int(offset))
        limit = max(1, min(int(limit), 100))
        if query and not offset and character_offset <= 0:
            offset = next((i for i, line in enumerate(lines) if query.casefold() in line.casefold()), offset)
        full_excerpt = "".join(lines[offset:offset + limit])
        character_offset = max(0, int(character_offset))
        excerpt = full_excerpt[character_offset:]
        data = {"artifact_id": artifact_id, "line_start": offset + 1,
                "line_end": min(len(lines), offset + limit), "total_lines": len(lines)}

        def page(length):
            partial = length < len(excerpt)
            result = {**data, "excerpt": excerpt[:length], "truncated": offset > 0 or length < len(body)}
            if partial:
                result["next_offset"] = offset
                result["next_character_offset"] = character_offset + length
            elif data["line_end"] < len(lines):
                result["next_offset"] = data["line_end"]
            return result

        # Fit the serialized envelope, including escaping and cursor digits.
        # A complete page needs less metadata than a continuation.
        if len(excerpt) <= 2 * budget and estimate(page(len(excerpt))) <= budget:
            return page(len(excerpt))
        lo, hi = 0, min(len(excerpt) - 1, 2 * budget)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if estimate(page(mid)) <= budget:
                lo = mid
            else:
                hi = mid - 1
        if lo:
            return page(lo)
        if turn := active_metrics.get():
            turn.artifact_budget_errors += 1
        return {"category": "artifact_budget_too_small", "error": "Increase the excerpt budget."}
