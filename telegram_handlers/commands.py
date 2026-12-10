from __future__ import annotations

from telegram import Update
from telegram.ext import ContextTypes

from telegram.constants import ParseMode
from telegram_helpers import allow_user, deny_user, is_allowed, is_owner, list_users
from telegram_helpers.allowlist import require_allowed, require_owner


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context
    user = update.effective_user
    if user is None or update.message is None:
        return

    if not is_allowed(user.id):
        await update.message.reply_text(
            "This bot is private.\n"
            f"Your Telegram user id is `{user.id}`. Ask the owner to add you with /allow.",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    role = "owner" if is_owner(user.id) else "allowed user"
    await update.message.reply_text(
        f"Hi {user.first_name}. You are an {role}.\n\n"
        "Send text, a photo, a video, a PDF, an audio file, or a voice note.\n"
        "Reply to a message to talk about it, or react with an emoji.\n"
        "The assistant can remember facts, search the web, and calculate.\n"
        "This chat remembers the recent conversation. Facts that should last are saved in memory.\n"
        "I react to your message, then send the full answer.\n\n"
        "Commands: /help /users /allow /deny"
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context
    if not await require_allowed(update):
        return
    assert update.message is not None
    await update.message.reply_text(
        "*Usage*\n"
        "• Send any text → the local model, with this chat's recent conversation, memory, and search\n"
        "• Send a photo, video, PDF, audio file, or text file. A caption is the question\n"
        "• Reply to a message, or react with an emoji, to talk about that message\n"
        "• Send a voice note → it is transcribed, then answered\n"
        "• Ask to be reminded → this chat gets a message at that time\n"
        "• Send a link, or ask it to read a page → Firecrawl\n"
        "• /users — show owners and allowed users\n\n"
        "*Owner only*\n"
        "• `/allow <telegram_user_id>`\n"
        "• `/deny <telegram_user_id>`",
        parse_mode=ParseMode.MARKDOWN,
    )


async def users_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context
    if not await require_allowed(update):
        return
    assert update.message is not None
    listing = list_users()
    owners = ", ".join(str(i) for i in listing["owners"]) or "(none)"
    allowed = ", ".join(str(i) for i in listing["allowed"]) or "(none)"
    await update.message.reply_text(
        f"Owners: `{owners}`\nAllowed: `{allowed}`",
        parse_mode=ParseMode.MARKDOWN,
    )


async def allow_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_owner(update):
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
    if allow_user(user_id):
        await update.message.reply_text(f"Allowed `{user_id}`.", parse_mode=ParseMode.MARKDOWN)
    else:
        await update.message.reply_text(
            f"`{user_id}` is already allowed (or is an owner).",
            parse_mode=ParseMode.MARKDOWN,
        )


async def deny_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_owner(update):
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
    if is_owner(user_id):
        await update.message.reply_text(
            "Cannot deny an owner. Remove them from OWNER_TELEGRAM_IDS."
        )
        return
    if deny_user(user_id):
        await update.message.reply_text(f"Denied `{user_id}`.", parse_mode=ParseMode.MARKDOWN)
    else:
        await update.message.reply_text(
            f"`{user_id}` was not on the allowlist.",
            parse_mode=ParseMode.MARKDOWN,
        )
