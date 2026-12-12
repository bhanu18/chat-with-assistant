from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from telegram.ext import Application

from configs import load_config
from jobs import close_redis, connect, ping_redis
from tools.reminders import configure_reminders
from telegram_handlers import register_handlers
from telegram_helpers import configure_allowlist, configure_recent, configure_voice
from telegram_helpers.reminders import reminder_loop

logger = logging.getLogger(__name__)

CONFIG: dict[str, Any] = {}
_REMINDER_TASK: asyncio.Task[None] | None = None


async def post_init(application: Application) -> None:
    global _REMINDER_TASK
    await connect(CONFIG["redis_url"])
    _REMINDER_TASK = asyncio.create_task(reminder_loop(application))

async def on_shutdown(application: Application) -> None:
    del application
    global _REMINDER_TASK
    task = _REMINDER_TASK
    _REMINDER_TASK = None
    if task is not None:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    await close_redis()

def main() -> None:
    global CONFIG

    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
    )
    # HTTPX request URLs contain Telegram's bot token.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.environ.setdefault("LANGSMITH_TRACING", "false")
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

    CONFIG = load_config()
    configure_reminders(CONFIG["data_dir"])
    configure_recent(CONFIG["data_dir"])
    configure_voice(CONFIG["whisper_model"])
    ping_redis(CONFIG["redis_url"])
    configure_allowlist(set(CONFIG["owner_ids"]), CONFIG["allowlist_path"])

    app = (
        Application.builder()
        .token(CONFIG["telegram_bot_token"])
        .post_init(post_init)
        .post_shutdown(on_shutdown)
        .build()
    )
    register_handlers(app)

    logger.info("Starting bot. Model runs are queued for the worker.")
    app.run_polling(allowed_updates=["message", "edited_message", "message_reaction"])

if __name__ == "__main__":
    main()
