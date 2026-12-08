from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    MessageReactionHandler,
    filters,
)

from configs import (
    MAX_IMAGE_BYTES,
    MAX_VIDEO_BYTES,
    MAX_VIDEO_SECONDS,
    MAX_VOICE_BYTES,
    MAX_VOICE_SECONDS,
    load_config,
)
from jobs import (
    close_redis,
    connect,
    ping_redis,
)
from tools.reminders import configure_reminders
from telegram_helpers import (
    added_emojis,
    allow_user,
    compose_text,
    configure_allowlist,
    configure_recent,
    configure_voice,
    decode_text_file,
    deny_user,
    file_prompt,
    is_allowed,
    is_owner,
    list_users,
    media_kind,
    recall,
    too_large_text,
    upload_kind,
    upload_limit,
)

from telegram_helpers.allowlist import require_allowed, require_owner
from telegram_helpers.media import answer_image, answer_pdf, answer_speech, answer_video
from telegram_helpers.reminders import reminder_loop
from telegram_helpers.replies import stream_reply
from telegram_helpers.uploads import download_telegram_file

logger = logging.getLogger(__name__)

CONFIG: dict[str, Any] = {}

_REMINDER_TASK: asyncio.Task[None] | None = None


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

async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_allowed(update):
        return
    message = update.message
    if message is None or not message.photo:
        return
    photo = message.photo[-1]
    if photo.file_size is not None and photo.file_size > MAX_IMAGE_BYTES:
        await message.reply_text("That image is too large. The limit is 8 MB.")
        return
    try:
        data = await download_telegram_file(context, photo.file_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("telegram photo download failed")
        await message.reply_text(f"Could not download that image:\n{exc}")
        return
    await answer_image(update, context, data, message.caption or "")

async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_allowed(update):
        return
    message = update.message
    if message is None or message.document is None:
        return

    document = message.document
    filename = document.file_name or "upload.txt"
    kind = upload_kind(filename, document.mime_type)
    if not kind:
        await message.reply_text(
            "Send a photo, a video, a PDF, an audio file, "
            "or a text file (code, markdown, json, csv, and similar)."
        )
        return
    limit = upload_limit(kind)
    if document.file_size is not None and document.file_size > limit:
        await message.reply_text(too_large_text(kind, filename))
        return

    try:
        data = await download_telegram_file(context, document.file_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("telegram file download failed")
        await message.reply_text(f"Could not download that file:\n{exc}")
        return
    if len(data) > limit:
        await message.reply_text(too_large_text(kind, filename))
        return

    caption = message.caption or ""
    if kind == "pdf":
        await answer_pdf(update, context, data, filename, caption)
        return
    if kind == "image":
        await answer_image(update, context, data, caption)
        return
    if kind == "video":
        await answer_video(update, context, data, document.mime_type or "video/mp4", caption)
        return
    if kind == "audio":
        await answer_speech(update, context, data, "an audio file", caption)
        return

    try:
        body = decode_text_file(data)
    except ValueError as exc:
        await message.reply_text(str(exc))
        return
    if not body.strip():
        await message.reply_text("That file is empty.")
        return
    prompt = compose_text(message, file_prompt(filename, body, caption.strip()))
    await stream_reply(update, context, prompt)

async def on_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_allowed(update):
        return
    message = update.message
    if message is None or message.voice is None:
        return
    voice = message.voice
    if voice.duration > MAX_VOICE_SECONDS:
        await message.reply_text("Voice notes longer than 3 minutes are not accepted.")
        return
    if voice.file_size is not None and voice.file_size > MAX_VOICE_BYTES:
        await message.reply_text("That voice note is too large.")
        return
    try:
        data = await download_telegram_file(context, voice.file_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("telegram voice download failed")
        await message.reply_text(f"Could not download that voice note:\n{exc}")
        return
    await answer_speech(update, context, data, "a voice note", message.caption or "")

async def on_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_allowed(update):
        return
    message = update.message
    if message is None or message.audio is None:
        return
    audio = message.audio
    if audio.duration is not None and audio.duration > MAX_VOICE_SECONDS:
        await message.reply_text("Audio longer than 3 minutes is not accepted.")
        return
    if audio.file_size is not None and audio.file_size > MAX_VOICE_BYTES:
        await message.reply_text("That audio file is too large.")
        return
    try:
        data = await download_telegram_file(context, audio.file_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("telegram audio download failed")
        await message.reply_text(f"Could not download that audio:\n{exc}")
        return
    await answer_speech(update, context, data, "an audio file", message.caption or "")

async def on_video(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_allowed(update):
        return
    message = update.message
    if message is None:
        return
    media = message.video or message.video_note or message.animation
    if media is None:
        return
    duration = getattr(media, "duration", None)
    if duration is not None and duration > MAX_VIDEO_SECONDS:
        await message.reply_text("Videos longer than 60 seconds are not accepted.")
        return
    file_size = getattr(media, "file_size", None)
    if file_size is not None and file_size > MAX_VIDEO_BYTES:
        await message.reply_text("That video is too large. The limit is 20 MB.")
        return
    try:
        data = await download_telegram_file(context, media.file_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("telegram video download failed")
        await message.reply_text(f"Could not download that video:\n{exc}")
        return
    mime = getattr(media, "mime_type", None) or "video/mp4"
    await answer_video(update, context, data, mime, message.caption or "")

async def on_sticker(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_allowed(update):
        return
    message = update.message
    if message is None or message.sticker is None:
        return
    sticker = message.sticker
    if sticker.is_animated or sticker.is_video:
        await message.reply_text("I can read a still sticker. Animated and video stickers are not.")
        return
    try:
        data = await download_telegram_file(context, sticker.file_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("telegram sticker download failed")
        await message.reply_text(f"Could not download that sticker:\n{exc}")
        return
    await answer_image(update, context, data, message.caption or "What is this sticker?")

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

async def on_reaction(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_allowed(update):
        return
    reaction = update.message_reaction
    if reaction is None:
        return
    added = added_emojis(reaction.old_reaction, reaction.new_reaction)
    if not added:
        return
    chat_id = reaction.chat.id
    remembered = recall(chat_id, reaction.message_id)
    if remembered is None:
        await context.bot.send_message(
            chat_id=chat_id,
            text="I saw that reaction, but that message is no longer in this session.",
            reply_to_message_id=reaction.message_id,
        )
        return
    emoji = ", ".join(added)
    await stream_reply(
        update,
        context,
        (
            f"The user reacted with {emoji} to this message:\n"
            f"---\n{remembered}\n---"
        ),
        reply_to_message_id=reaction.message_id,
    )

async def on_unsupported(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context
    if not await require_allowed(update):
        return
    message = update.effective_message
    if message is None:
        return
    await message.reply_text("I can't read that kind of message.")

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
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("users", users_cmd))
    app.add_handler(CommandHandler("allow", allow_cmd))
    app.add_handler(CommandHandler("deny", deny_cmd))
    app.add_handler(MessageHandler(filters.UpdateType.EDITED_MESSAGE, on_edited))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.Document.ALL, on_document))
    app.add_handler(MessageHandler(filters.VOICE, on_voice))
    app.add_handler(MessageHandler(filters.AUDIO, on_audio))
    app.add_handler(
        MessageHandler(filters.VIDEO | filters.VIDEO_NOTE | filters.ANIMATION, on_video)
    )
    app.add_handler(MessageHandler(filters.Sticker.ALL, on_sticker))
    app.add_handler(MessageHandler(filters.LOCATION | filters.VENUE, on_place))
    app.add_handler(MessageHandler(filters.CONTACT, on_contact))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_handler(
        MessageHandler(
            filters.UpdateType.MESSAGE
            & ~filters.COMMAND
            & ~filters.StatusUpdate.ALL
            & ~filters.TEXT
            & ~filters.PHOTO
            & ~filters.Document.ALL
            & ~filters.VOICE
            & ~filters.AUDIO
            & ~filters.VIDEO
            & ~filters.VIDEO_NOTE
            & ~filters.ANIMATION
            & ~filters.Sticker.ALL
            & ~filters.LOCATION
            & ~filters.VENUE
            & ~filters.CONTACT,
            on_unsupported,
        )
    )
    app.add_handler(MessageReactionHandler(on_reaction))

    logger.info("Starting bot. Model runs are queued for the worker.")
    app.run_polling(allowed_updates=["message", "edited_message", "message_reaction"])

if __name__ == "__main__":
    main()
