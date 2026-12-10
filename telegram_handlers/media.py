from __future__ import annotations

from telegram import Update
from telegram.ext import ContextTypes

import logging

from configs import (
    MAX_IMAGE_BYTES, MAX_VIDEO_BYTES, MAX_VIDEO_SECONDS,
    MAX_VOICE_BYTES, MAX_VOICE_SECONDS,
)
from telegram_helpers import (
    compose_text, decode_text_file, file_prompt, too_large_text, upload_kind, upload_limit,
)
from telegram_helpers.allowlist import require_allowed
from telegram_helpers.media import answer_image, answer_pdf, answer_speech, answer_video
from telegram_helpers.replies import stream_reply
from telegram_helpers.uploads import download_telegram_file

logger = logging.getLogger(__name__)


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
