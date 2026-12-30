from __future__ import annotations

from telegram import Update
from telegram.ext import ContextTypes

from telegram.constants import ParseMode
from telegram_helpers import allow_user, deny_user, is_owner, list_users
from telegram_helpers.allowlist import require_allowed, require_owner


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context
    user = update.effective_user
    if user is None or update.message is None or not await require_allowed(update):
        return

    owner = is_owner(user.id)
    role = "owner" if owner else "allowed user"
    commands = "/help /gmail /users" + (" /allow /deny" if owner else "")
    await update.message.reply_text(
        f"Hi {user.first_name}. You are an {role}.\n\n"
        "Send text, a photo, a video, a PDF, an audio file, or a voice note.\n"
        "Reply to a message to talk about it, or react with an emoji.\n"
        "The assistant can remember facts, search the web, and calculate.\n"
        "This chat remembers the recent conversation. Facts that should last are saved in memory.\n"
        "I react to your message, then send the full answer.\n\n"
        f"Commands: {commands}"
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context
    if not await require_allowed(update):
        return
    assert update.message is not None
    text = (
        "*How to use this chat*\n"
        "Type a question or send a voice note. Reply to a message to follow up, "
        "or react with an emoji for a short response.\n\n"
        "*Try asking*\n"
        "• What time is it in Tokyo?\n"
        "• Search the web for weekend events in Bangkok.\n"
        "• Remind me in 30 minutes to check the oven.\n"
        "• Remember that I prefer short replies.\n\n"
        "*Files and links*\n"
        "Add your question as a caption to a photo, video, PDF, or text file. "
        "You can also paste a link and ask for a summary.\n"
        "• Photos up to 8 MB, PDFs up to 15 MB, text files up to 1 MB\n"
        "• Video up to 60 seconds and 20 MB\n"
        "• Voice notes and audio up to 3 minutes and 8 MB\n\n"
        "*Commands*\n"
        "/gmail — In a private chat, get a sign-in code to manage Gmail connections in the local app.\n"
        "/users — List owners and allowed users."
    )
    if is_owner(update.effective_user.id):
        text += (
            "\n\n*Owner commands*\n"
            "/allow `<user_id>` — Grant access.\n"
            "/deny `<user_id>` — Revoke access."
        )
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN)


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
