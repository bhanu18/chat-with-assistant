"""Firecrawl tools from the Docker MCP gateway."""

from __future__ import annotations

import json
import os
from typing import Any

MAX_FIRECRAWL_CHARS = 12_000
DEFAULT_FIRECRAWL_TOOLS = (
    "firecrawl_search",
    "firecrawl_scrape",
    "firecrawl_map",
    "firecrawl_crawl",
    "firecrawl_check_crawl_status",
)


def firecrawl_enabled() -> bool:
    raw = os.getenv("FIRECRAWL_MCP", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def firecrawl_tool_names() -> set[str] | None:
    raw = os.getenv("FIRECRAWL_TOOLS", "").strip()
    if not raw or raw.lower() == "default":
        return set(DEFAULT_FIRECRAWL_TOOLS)
    if raw.lower() == "all":
        return None
    return {part.strip() for part in raw.split(",") if part.strip()}


def _truncate_mcp_result(result: Any) -> Any:
    from langchain_core.messages import ToolMessage
    from mcp.types import CallToolResult, TextContent

    if isinstance(result, ToolMessage):
        content = result.content
        text = content if isinstance(content, str) else json.dumps(content, default=str)
        if len(text) > MAX_FIRECRAWL_CHARS:
            result.content = text[:MAX_FIRECRAWL_CHARS] + "\n…(truncated)"
        return result
    if isinstance(result, CallToolResult):
        parts: list[str] = []
        for block in result.content:
            text = getattr(block, "text", None)
            if isinstance(text, str):
                parts.append(text)
        joined = "".join(parts)
        if len(joined) > MAX_FIRECRAWL_CHARS:
            result.content = [
                TextContent(type="text", text=joined[:MAX_FIRECRAWL_CHARS] + "\n…(truncated)")
            ]
    return result


async def _cap_firecrawl_result(request: Any, handler: Any) -> Any:
    return _truncate_mcp_result(await handler(request))


async def _fetch_firecrawl_tools() -> list[Any]:
    from langchain_mcp_adapters.client import MultiServerMCPClient

    gateway_url = os.getenv("FIRECRAWL_MCP_URL", "").strip()
    if gateway_url:
        client = MultiServerMCPClient(
            {"firecrawl": {"transport": "http", "url": gateway_url}},
            tool_interceptors=[_cap_firecrawl_result],
        )
        return await client.get_tools()

    client = MultiServerMCPClient(
        {
            "firecrawl": {
                "transport": "stdio",
                "command": "docker",
                "args": [
                    "mcp",
                    "gateway",
                    "run",
                    "--transport",
                    "stdio",
                    "--servers",
                    "firecrawl",
                    "--watch=false",
                ],
                "env": dict(os.environ),
            }
        },
        tool_interceptors=[_cap_firecrawl_result],
    )
    return await client.get_tools()


async def load_firecrawl_tools() -> list[Any]:
    """Tools from the Docker MCP gateway's Firecrawl server.

    Await this on the worker loop. ``asyncio.run`` cannot start a second loop there.
    """
    if not firecrawl_enabled():
        return []
    try:
        tools = await _fetch_firecrawl_tools()
    except Exception as exc:
        raise SystemExit(
            "Cannot reach the Firecrawl MCP gateway. "
            f"{exc}"
        ) from exc
    by_name = {tool.name: tool for tool in tools}
    wanted = firecrawl_tool_names()
    if wanted is None:
        return list(tools)
    missing = sorted(wanted - set(by_name))
    if missing:
        available = ", ".join(sorted(by_name)) or "(none)"
        raise SystemExit(
            f"Firecrawl MCP is missing {', '.join(missing)}. Available: {available}."
        )
    selected = [by_name[name] for name in DEFAULT_FIRECRAWL_TOOLS if name in wanted]
    selected.extend(
        by_name[name] for name in sorted(wanted) if name not in DEFAULT_FIRECRAWL_TOOLS
    )
    return selected
