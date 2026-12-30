"""Direct user actions. Pairing codes and callback data never enter the agent."""
from telegram import CopyTextButton, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import TelegramError
from telegram.ext import ContextTypes
from redis.exceptions import RedisError

from configs import GENERATION_TIMEOUT_SEC
from jobs import RunTimeout, submit_run, wait_for_run
from jobs.gmail import issue_code, resolve
from model.telegram_quotes import SIGN_IN_LABEL
from telegram_helpers.allowlist import is_allowed, is_owner, require_allowed


async def gmail_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not await require_allowed(update):
        return
    uid = update.effective_user.id
    if update.effective_chat.type != "private" or update.effective_chat.id != uid:
        await update.message.reply_text("Use /gmail in your private chat.")
        return
    code = await issue_code(uid)
    keyboard = InlineKeyboardMarkup([[
        InlineKeyboardButton("Copy sign-in code", copy_text=CopyTextButton(text=code)),
    ]])
    access = "an admin overview of all Gmail connections" if is_owner(uid) else "access to your connections"
    await update.message.reply_text(
        f"Telegram user {uid}\n{SIGN_IN_LABEL} {code}\n"
        f"This code grants {access} in the local frontend. "
        "Use it within five minutes on a trusted computer. Do not share it.",
        reply_markup=keyboard, protect_content=True)


async def preview(bot, chat, data):
    if data["uid"] != chat:
        return
    ticket = data["ticket"]
    keyboard = InlineKeyboardMarkup([[
        InlineKeyboardButton("Save draft", callback_data="gmail:save:" + ticket),
        InlineKeyboardButton("Cancel", callback_data="gmail:cancel:" + ticket),
    ]])
    text = f"Gmail draft preview\nTo: {data['to']}\nSubject: {data['subject']}\n\n{data['body']}"
    # Even supplementary Unicode characters fit Telegram's UTF-16 limit.
    for start in range(0, len(text), 2000):
        prefix = "Gmail draft continued\n" if start else ""
        await bot.send_message(chat_id=chat, text=prefix + text[start:start + 2000],
                               disable_web_page_preview=True, protect_content=True)
    await bot.send_message(chat_id=chat, text="Save this draft in Gmail? Approval expires in 10 minutes. "
                           "Nothing will be sent.", reply_markup=keyboard)


async def gmail_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    uid = query.from_user.id
    chat = update.effective_chat
    if not is_allowed(uid) or not chat or chat.type != "private" or chat.id != uid:
        await query.answer("Unavailable.", show_alert=True)
        return
    _, action, ticket = query.data.split(":")
    if not await resolve(uid, chat.id, ticket, action == "save"):
        await query.answer("Expired or already handled.", show_alert=True)
        return
    try:
        await query.answer()
        await query.edit_message_reply_markup(reply_markup=None)
    except TelegramError:
        pass  # Redis has already consumed this button.
    text = "Draft cancelled. Nothing saved."
    if action == "save":
        try:
            run = await submit_run(chat.id, ticket, user_id=uid, private=True, job_type="gmail_save")
            result = await wait_for_run(run, GENERATION_TIMEOUT_SEC + 60)
            text = result.get("answer") or "Check Gmail Drafts before retrying."
        except (RunTimeout, OSError, RedisError):
            text = "Save status unknown. Check Gmail Drafts before retrying."
    await context.bot.send_message(chat_id=chat.id, text=text)
