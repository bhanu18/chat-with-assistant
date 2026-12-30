from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from telegram import Update
from telegram.ext import Application, TypeHandler

from configs import load_config
from jobs import close_redis, connect, ping_redis
from tools.reminders import configure_reminders
from telegram_handlers import register_handlers
from telegram_helpers import configure_allowlist, configure_recent, configure_voice
from telegram_helpers.reminders import reminder_loop
from telegram_helpers.proactive import proactive_loop, track_activity

logger = logging.getLogger(__name__)

CONFIG: dict[str, Any] = {}
_REMINDER_TASK: asyncio.Task[None] | None = None
_PROACTIVE_TASK: asyncio.Task[None] | None = None


async def post_init(application: Application) -> None:
    global _REMINDER_TASK, _PROACTIVE_TASK
    await connect(CONFIG["redis_url"])
    _REMINDER_TASK = asyncio.create_task(reminder_loop(application))
    policy = CONFIG["proactive"]
    if policy.enabled:
        application.bot_data["proactive"] = policy
        application.add_handler(TypeHandler(Update, track_activity), group=-1)
        _PROACTIVE_TASK = asyncio.create_task(proactive_loop(application, policy))
        logger.info("Proactive scheduler enabled (owner_only=%s)", policy.owner_only)

async def on_shutdown(application: Application) -> None:
    del application
    global _REMINDER_TASK, _PROACTIVE_TASK
    tasks = [task for task in (_REMINDER_TASK, _PROACTIVE_TASK) if task is not None]
    _REMINDER_TASK = _PROACTIVE_TASK = None
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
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
    app.run_polling(allowed_updates=["message", "edited_message", "message_reaction", "callback_query"])

if __name__ == "__main__":
    main()
