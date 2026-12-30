"""Choose input reactions and format Telegram replies."""

from __future__ import annotations

import json
import logging
import os
import re
import time

from typing import Any

from telegram import Message, Update
from telegram.ext import ContextTypes
from telegram.error import TelegramError

from configs import GENERATION_TIMEOUT_SEC, TELEGRAM_MAX_MESSAGE
from jobs import RunTimeout, cancel_run, submit_run, wait_for_run
from model.telegram_quotes import GMAIL_PREFIX
from telegram_helpers.messages import message_label
from telegram_helpers.recent import remember

logger = logging.getLogger(__name__)

BUSY_CHATS: set[int] = set()


def truncate(text: str, limit: int = TELEGRAM_MAX_MESSAGE) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def input_reaction(message: Message, text: str | None = None) -> str:
    body = (text if text is not None else message.text or message.caption or "").casefold()
    words = set(re.findall(r"\w+", body))
    if words & {"sad", "sorry", "upset", "lonely", "grief", "died", "hurt"} or any(e in body for e in ("😢", "😭", "💔")):
        return "❤"
    if words & {"thanks", "thank", "appreciate"}:
        return "🙏"
    if words & {"congratulations", "congrats", "birthday", "celebrate", "passed", "won"}:
        return "🎉"
    if "?" in body or words & {"why", "how", "what", "when", "where", "explain", "help"}:
        return "🤔"
    if words & {"love", "lovely"} or "❤" in body:
        return "❤"
    if any(getattr(message, field, None) for field in ("voice", "audio", "photo", "video", "video_note", "document", "sticker", "animation")):
        return "👀"
    return "👍"


def _reaction_error(exc: TelegramError) -> str:
    reason = str(exc)
    for key in ("TELEGRAM_BOT_TOKEN", "LM_API_TOKEN"):
        secret = os.getenv(key)
        if secret:
            reason = reason.replace(secret, "[redacted]")
    reason = re.sub(r"https?://\S+", "[url]", reason, flags=re.IGNORECASE)
    reason = re.sub(r"\d{5,}(:|%3[aA])[\w-]+", "[redacted]", reason)
    return " ".join(reason.split())[:240] or "No description"


async def react_to_input(message: Message, text: str | None = None) -> None:
    emoji = input_reaction(message, text)
    try:
        await message.set_reaction(emoji)
    except TelegramError as exc:
        logger.warning(
            "Could not react to message %s emoji=%s error=%s cause=%s reason=%s",
            message.message_id, emoji, type(exc).__name__,
            type(exc.__cause__).__name__ if exc.__cause__ else "none", _reaction_error(exc),
        )


async def stream_reply(update: Update, context: ContextTypes.DEFAULT_TYPE, content: str | list[dict[str, Any]], *, holds_busy: bool = False, reply_to_message_id: int | None = None) -> None:
    message = update.effective_message
    if update.effective_chat is None:
        return

    chat_id = update.effective_chat.id
    if message is not None:
        remember(chat_id, message.message_id, message_label(message))
    if not holds_busy:
        if chat_id in BUSY_CHATS:
            notice = "Still generating the previous reply. Try again in a moment."
            if message is not None and reply_to_message_id is None:
                await message.reply_text(notice)
            else:
                await context.bot.send_message(
                    chat_id=chat_id,
                    text=notice,
                    reply_to_message_id=reply_to_message_id,
                )
            return
        BUSY_CHATS.add(chat_id)
    started = time.monotonic()
    run_id = None
    run = {}
    delivered = False
    try:
        try:
            if message is not None and not holds_busy:
                await react_to_input(message)
            run_id = await submit_run(
                chat_id,
                content,
                user_id=update.effective_user.id if update.effective_user is not None else None,
                private=update.effective_chat.type == "private",
            )
            try:
                run = await wait_for_run(run_id, GENERATION_TIMEOUT_SEC + 60)
            except RunTimeout as exc:
                await cancel_run(run_id)
                if exc.status == "queued":
                    shown = "The queue did not pick up this run. Is the worker running?"
                else:
                    shown = "The model took too long to answer."
            else:
                if run["status"] == "error":
                    shown = run["error"] or "Model error"
                else:
                    shown = run["answer"].strip() or "(empty reply from model)"
        except Exception as exc:  # noqa: BLE001
            logger.exception("unexpected error while waiting for the run")
            shown = f"Bot error:\n{exc}"

        if (run.get("status") == "done" and run.get("gmail_preview")
                and update.effective_chat.type == "private" and update.effective_user
                and update.effective_user.id == chat_id):
            from telegram_handlers.gmail import preview
            from jobs.gmail import pending
            proposal = await pending(chat_id, run["gmail_preview"])
            if proposal:
                await preview(context.bot, chat_id, proposal)
            else:
                await context.bot.send_message(chat_id=chat_id, text="Preview expired. Ask for another draft.")
            delivered = True
            return
        options = {"disable_web_page_preview": True, "protect_content": True} if shown.startswith(GMAIL_PREFIX) else {}
        if message is not None and reply_to_message_id is None:
            answer = await message.reply_text(truncate(shown), **options)
        else:
            answer = await context.bot.send_message(
                chat_id=chat_id,
                text=truncate(shown),
                reply_to_message_id=reply_to_message_id,
                **options,
            )
        delivered = True
        remember(chat_id, answer.message_id, shown)
    finally:
        BUSY_CHATS.discard(chat_id)
        logger.info("%s", json.dumps({"stage": "telegram_reply", "turn_id": run_id,
                    "end_to_end_ms": round((time.monotonic() - started) * 1000), "delivered": delivered}))
