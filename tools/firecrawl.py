"""Firecrawl tools from the Docker MCP gateway."""

from __future__ import annotations

import os
from typing import Any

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


async def _fetch_firecrawl_tools() -> list[Any]:
    from langchain_mcp_adapters.client import MultiServerMCPClient

    gateway_url = os.getenv("FIRECRAWL_MCP_URL", "").strip()
    if gateway_url:
        client = MultiServerMCPClient(
            {"firecrawl": {"transport": "http", "url": gateway_url}},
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
        return list(tools) + _basic_wrappers(by_name)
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
    return selected + _basic_wrappers({tool.name: tool for tool in selected})


def _basic_wrappers(by_name: dict[str, Any]) -> list[Any]:
    """Small schemas for common operations; original tools remain registered."""
    from langchain_core.tools import StructuredTool
    result = []
    if "firecrawl_search" in by_name:
        async def search_web(query: str, limit: int = 5) -> Any:
            return await by_name["firecrawl_search"].ainvoke({"query": query, "limit": max(1, min(limit, 5))})
        result.append(StructuredTool.from_function(coroutine=search_web, name="search_web",
                      description="Search the web with Firecrawl; returns titles, URLs, and excerpts. Use discovery for advanced Firecrawl options."))
    if "firecrawl_scrape" in by_name:
        async def read_web_page(url: str) -> Any:
            return await by_name["firecrawl_scrape"].ainvoke({"url": url, "formats": ["markdown"], "onlyMainContent": True})
        result.append(StructuredTool.from_function(coroutine=read_web_page, name="read_web_page",
                      description="Read the main text of a web page. Use discovery for advanced Firecrawl options."))
    return result
