from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest, RetryAfter
from telegram.ext import ContextTypes

from bot.llm import LlamaCppError

if TYPE_CHECKING:
    from bot.allowlist import Allowlist
    from bot.llm import LlamaCppClient

logger = logging.getLogger(__name__)

TELEGRAM_MAX_MESSAGE = 4096
EDIT_MIN_INTERVAL_SEC = 0.45
PLACEHOLDER = "…"


def _truncate(text: str, limit: int = TELEGRAM_MAX_MESSAGE) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


async def _require_allowed(update: Update, allowlist: Allowlist) -> bool:
    user = update.effective_user
    if user is None:
        return False
    if allowlist.is_allowed(user.id):
        return True
    if update.message:
        await update.message.reply_text(
            "You are not allowed to use this bot. Ask the owner to /allow your Telegram user id.\n"
            f"Your id: `{user.id}`",
            parse_mode=ParseMode.MARKDOWN,
        )
    return False


async def _require_owner(update: Update, allowlist: Allowlist) -> bool:
    user = update.effective_user
    if user is None:
        return False
    if allowlist.is_owner(user.id):
        return True
    if update.message:
        await update.message.reply_text("Only the bot owner can run this command.")
    return False


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    allowlist: Allowlist = context.application.bot_data["allowlist"]
    user = update.effective_user
    if user is None or update.message is None:
        return

    if not allowlist.is_allowed(user.id):
        await update.message.reply_text(
            "This bot is private.\n"
            f"Your Telegram user id is `{user.id}`. Ask the owner to add you with /allow.",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    role = "owner" if allowlist.is_owner(user.id) else "allowed user"
    await update.message.reply_text(
        f"Hi {user.first_name}. You are an {role}.\n\n"
        "Send any text and I will call your local llama.cpp model.\n"
        "Each message is independent (no chat memory).\n"
        "Replies stream into a single message.\n\n"
        "Commands: /help /users /allow /deny"
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    allowlist: Allowlist = context.application.bot_data["allowlist"]
    if not await _require_allowed(update, allowlist):
        return
    assert update.message is not None

    text = (
        "*Usage*\n"
        "• Send any text → streamed reply from llama.cpp (stateless)\n"
        "• /users — show owners and allowed users\n\n"
        "*Owner only*\n"
        "• `/allow <telegram_user_id>`\n"
        "• `/deny <telegram_user_id>`"
    )
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN)


async def users_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    allowlist: Allowlist = context.application.bot_data["allowlist"]
    if not await _require_allowed(update, allowlist):
        return
    assert update.message is not None

    listing = allowlist.list_users()
    owners = ", ".join(str(i) for i in listing["owners"]) or "(none)"
    allowed = ", ".join(str(i) for i in listing["allowed"]) or "(none)"
    await update.message.reply_text(
        f"Owners: `{owners}`\nAllowed: `{allowed}`",
        parse_mode=ParseMode.MARKDOWN,
    )


async def allow_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    allowlist: Allowlist = context.application.bot_data["allowlist"]
    if not await _require_owner(update, allowlist):
        return
    assert update.message is not None

    if not context.args:
        await update.message.reply_text("Usage: /allow <telegram_user_id>")
        return
    try:
        user_id = int(context.args[0])
    except ValueError:
        await update.message.reply_text("User id must be an integer.")
        return

    added = allowlist.allow(user_id)
    if added:
        await update.message.reply_text(f"Allowed `{user_id}`.", parse_mode=ParseMode.MARKDOWN)
    else:
        await update.message.reply_text(
            f"`{user_id}` is already allowed (or is an owner).",
            parse_mode=ParseMode.MARKDOWN,
        )


async def deny_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    allowlist: Allowlist = context.application.bot_data["allowlist"]
    if not await _require_owner(update, allowlist):
        return
    assert update.message is not None

    if not context.args:
        await update.message.reply_text("Usage: /deny <telegram_user_id>")
        return
    try:
        user_id = int(context.args[0])
    except ValueError:
        await update.message.reply_text("User id must be an integer.")
        return

    if allowlist.is_owner(user_id):
        await update.message.reply_text("Cannot deny an owner. Remove them from OWNER_TELEGRAM_IDS.")
        return

    removed = allowlist.deny(user_id)
    if removed:
        await update.message.reply_text(f"Denied `{user_id}`.", parse_mode=ParseMode.MARKDOWN)
    else:
        await update.message.reply_text(
            f"`{user_id}` was not on the allowlist.",
            parse_mode=ParseMode.MARKDOWN,
        )


async def _safe_edit(message, text: str) -> None:
    try:
        await message.edit_text(_truncate(text))
    except RetryAfter as exc:
        await asyncio.sleep(exc.retry_after)
        await message.edit_text(_truncate(text))
    except BadRequest as exc:
        # Ignore "message is not modified" and similar benign cases.
        if "not modified" not in str(exc).lower():
            logger.warning("edit_text failed: %s", exc)


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    allowlist: Allowlist = context.application.bot_data["allowlist"]
    llm: LlamaCppClient = context.application.bot_data["llm"]
    busy_chats: set[int] = context.application.bot_data["busy_chats"]

    if not await _require_allowed(update, allowlist):
        return
    if update.message is None or update.effective_chat is None:
        return

    chat_id = update.effective_chat.id
    user_text = (update.message.text or "").strip()
    if not user_text:
        return

    if chat_id in busy_chats:
        await update.message.reply_text("Still generating the previous reply. Try again in a moment.")
        return

    busy_chats.add(chat_id)
    status = await update.message.reply_text(PLACEHOLDER)
    buffer = ""
    last_edit = 0.0
    last_sent = PLACEHOLDER

    try:
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

        async for delta in llm.stream_chat(user_text):
            buffer += delta
            now = time.monotonic()
            if now - last_edit >= EDIT_MIN_INTERVAL_SEC and buffer != last_sent:
                await _safe_edit(status, buffer)
                last_sent = buffer
                last_edit = now

        final = buffer.strip() or "(empty reply from model)"
        if final != last_sent:
            await _safe_edit(status, final)
    except LlamaCppError as exc:
        logger.exception("llama.cpp error")
        await _safe_edit(status, f"llama.cpp error:\n{exc}")
    except Exception as exc:  # noqa: BLE001 — surface unexpected failures to the chat
        logger.exception("unexpected error while streaming")
        await _safe_edit(status, f"Bot error:\n{exc}")
    finally:
        busy_chats.discard(chat_id)
