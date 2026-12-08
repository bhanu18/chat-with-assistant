"""Validate and prepare media before requesting an assistant reply."""

from __future__ import annotations

import asyncio
import logging

from telegram import Update
from telegram.ext import ContextTypes

from configs import MAX_IMAGE_BYTES, MAX_VIDEO_BYTES, MAX_VOICE_BYTES
from telegram_helpers.messages import compose_text, speech_prompt
from telegram_helpers.replies import BUSY_CHATS, react_to_input, stream_reply, truncate
from telegram_helpers.uploads import (
    PDF_PAGE_LIMIT, file_prompt, image_message, images_message,
    read_pdf, sniff_image_mime, video_message,
)
from telegram_helpers.voice import transcribe_voice

logger = logging.getLogger(__name__)


async def answer_image(update: Update, context: ContextTypes.DEFAULT_TYPE, data: bytes, caption: str) -> None:
    message = update.message
    if message is None:
        return
    if len(data) > MAX_IMAGE_BYTES:
        await message.reply_text("That image is too large. The limit is 8 MB.")
        return
    mime = sniff_image_mime(data)
    if mime is None:
        await message.reply_text("That file is not a jpeg, png, webp, or gif image.")
        return
    message = update.effective_message
    if message is None:
        return
    question = compose_text(message, caption.strip() or "Describe this image.")
    await stream_reply(update, context, image_message(data, mime, question))


async def answer_pdf(update: Update, context: ContextTypes.DEFAULT_TYPE, data: bytes, filename: str, caption: str) -> None:
    message = update.effective_message
    if message is None:
        return
    try:
        text, pages = await asyncio.to_thread(read_pdf, data)
    except ValueError as exc:
        await message.reply_text(str(exc))
        return
    question = caption.strip() or "Read this PDF."
    if text:
        await stream_reply(
            update,
            context,
            compose_text(message, file_prompt(filename, text, question)),
        )
        return
    if not pages:
        await message.reply_text("That PDF has no pages I can read.")
        return
    note = question
    if len(pages) == PDF_PAGE_LIMIT:
        note += " These are the first 3 pages. The PDF has no text layer."
    else:
        note += " The PDF has no text layer, so these are the pages."
    await stream_reply(
        update,
        context,
        images_message([(page, "image/png") for page in pages], compose_text(message, note)),
    )


async def answer_video(update: Update, context: ContextTypes.DEFAULT_TYPE, data: bytes, mime: str, caption: str) -> None:
    message = update.effective_message
    if message is None:
        return
    if len(data) > MAX_VIDEO_BYTES:
        await message.reply_text("That video is too large. The limit is 20 MB.")
        return
    sniffed = sniff_image_mime(data)
    question = compose_text(message, caption.strip() or "Describe this video.")
    if sniffed is not None:
        await stream_reply(update, context, image_message(data, sniffed, question))
        return
    await stream_reply(update, context, video_message(data, mime, question))


async def answer_speech(update: Update, context: ContextTypes.DEFAULT_TYPE, data: bytes, kind: str, caption: str) -> None:
    message = update.effective_message
    chat = update.effective_chat
    if message is None or chat is None:
        return
    if len(data) > MAX_VOICE_BYTES:
        await message.reply_text("That audio is too large.")
        return
    if chat.id in BUSY_CHATS:
        await message.reply_text("Still generating the previous reply. Try again in a moment.")
        return

    BUSY_CHATS.add(chat.id)
    try:
        await react_to_input(message)
        try:
            transcript = await asyncio.to_thread(transcribe_voice, data)
        except Exception as exc:  # noqa: BLE001
            logger.exception("audio transcription failed")
            await message.reply_text(truncate(f"Could not transcribe that audio:\n{exc}"))
            return
        if not transcript.strip():
            await message.reply_text("I couldn't hear any words in that audio.")
            return
        heard = truncate(transcript.strip(), 500)
        await message.reply_text(f"Heard: {heard}")
        await react_to_input(message, transcript)
        prompt = compose_text(message, speech_prompt(kind, transcript, caption))
        await stream_reply(update, context, prompt, holds_busy=True)
    finally:
        BUSY_CHATS.discard(chat.id)
