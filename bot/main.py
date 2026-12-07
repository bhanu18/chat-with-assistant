from __future__ import annotations

import logging

from telegram.ext import Application, CommandHandler, MessageHandler, filters

from bot.allowlist import Allowlist
from bot.config import load_settings
from bot.handlers import allow_cmd, deny_cmd, help_cmd, on_text, start, users_cmd
from bot.llm import LlamaCppClient


async def _shutdown(application: Application) -> None:
    llm: LlamaCppClient = application.bot_data["llm"]
    await llm.aclose()


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
    )
    settings = load_settings()
    allowlist = Allowlist(settings.data_dir / "allowed_users.json", settings.owner_ids)
    llm = LlamaCppClient(settings)

    app = (
        Application.builder()
        .token(settings.telegram_bot_token)
        .post_shutdown(_shutdown)
        .build()
    )
    app.bot_data["allowlist"] = allowlist
    app.bot_data["llm"] = llm
    app.bot_data["busy_chats"] = set()
    app.bot_data["settings"] = settings

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("users", users_cmd))
    app.add_handler(CommandHandler("allow", allow_cmd))
    app.add_handler(CommandHandler("deny", deny_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))

    logging.getLogger(__name__).info(
        "Starting bot → llama.cpp at %s (stateless streaming)",
        settings.llama_cpp_base_url,
    )
    app.run_polling(allowed_updates=["message"])


if __name__ == "__main__":
    main()
