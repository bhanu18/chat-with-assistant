from __future__ import annotations

from telegram import Update
from telegram.ext import ContextTypes

from telegram_helpers import compose_text, media_kind
from telegram_helpers.allowlist import require_allowed
from telegram_helpers.replies import stream_reply


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_allowed(update):
        return
    message = update.effective_message
    if message is None:
        return
    user_text = (message.text or "").strip()
    if not user_text:
        return
    await stream_reply(update, context, compose_text(message, user_text))


async def on_place(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_allowed(update):
        return
    message = update.message
    if message is None:
        return
    if message.venue is not None and message.venue.location is not None:
        venue = message.venue
        location = venue.location
        body = f"The user shared a place: {venue.title}"
        if venue.address:
            body += f", {venue.address}"
        body += f" ({location.latitude:.5f}, {location.longitude:.5f})."
    elif message.location is not None:
        location = message.location
        body = (
            "The user shared a location: "
            f"{location.latitude:.5f}, {location.longitude:.5f}."
        )
    else:
        return
    await stream_reply(update, context, compose_text(message, body))


async def on_contact(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_allowed(update):
        return
    message = update.message
    if message is None or message.contact is None:
        return
    contact = message.contact
    name = " ".join(part for part in (contact.first_name, contact.last_name) if part)
    body = f"The user shared a contact: {name or 'unknown'}, phone {contact.phone_number}."
    await stream_reply(update, context, compose_text(message, body))


async def on_edited(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_allowed(update):
        return
    message = update.edited_message
    if message is None:
        return
    if message.text:
        body = message.text
    elif message.caption or media_kind(message):
        kind = media_kind(message) or "message"
        body = f"[{kind}] {message.caption or ''}".strip()
    else:
        await message.reply_text("I saw the edit, but there is no text to read.")
        return
    await stream_reply(update, context, compose_text(message, body, edited=True))


async def on_unsupported(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context
    if not await require_allowed(update):
        return
    message = update.effective_message
    if message is None:
        return
    await message.reply_text("I can't read that kind of message.")
