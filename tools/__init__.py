"""Tools the Telegram bot gives the model."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from logger import configure_tool_log, log_call
from tools.clock import get_current_time
from tools.code import configure_sandbox, async_run_code
from tools.common import json_tool
from tools.firecrawl import load_firecrawl_tools
from tools.gmail import configure_gmail, create_email_draft, read_email_thread, search_emails
from tools.lookup import get_exchange_rate, get_weather, web_search
from tools.profile import update_profile
from tools.reminders import cancel_reminder, configure_reminders, list_reminders, set_reminder

LOCAL_TOOLS = (
    async_run_code,
    web_search,
    get_weather,
    get_exchange_rate,
    get_current_time,
    set_reminder,
    list_reminders,
    cancel_reminder,
    update_profile,
    search_emails,
    read_email_thread,
    create_email_draft,
)


async def load_tools(data_dir: Path) -> list[Callable[..., Any]]:
    """Open the data folder, then return every tool for the agent."""
    configure_sandbox(data_dir)
    configure_reminders(data_dir)
    configure_gmail(data_dir)
    configure_tool_log()
    local = [log_call(json_tool(fn)) for fn in LOCAL_TOOLS]
    return local + [log_call(tool) for tool in await load_firecrawl_tools()]
