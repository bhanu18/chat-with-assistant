"""Text the model sees: quotes, forwards, reactions, and speech."""

from __future__ import annotations

from typing import Any

from telegram import Message

from telegram_helpers.recent import QUOTE_LIMIT
from telegram_helpers.uploads import is_audio_upload, is_image_upload, is_pdf_upload, is_video_upload


def media_kind(message: Message) -> str:
    if message.photo:
        return "photo"
    if message.video or message.video_note or message.animation:
        return "video"
    if message.sticker:
        return "sticker"
    if message.voice or message.audio:
        return "audio"
    if message.venue:
        return "place"
    if message.location:
        return "location"
    if message.contact:
        return "contact"
    document = message.document
    if document is not None:
        name = document.file_name or ""
        if is_pdf_upload(name, document.mime_type):
            return "pdf"
        if is_image_upload(name, document.mime_type):
            return "photo"
        if is_video_upload(name, document.mime_type):
            return "video"
        if is_audio_upload(name, document.mime_type):
            return "audio"
        return "file"
    return ""


def message_label(message: Message) -> str:
    kind = media_kind(message)
    if message.text:
        return message.text
    if message.caption:
        return f"[{kind}] {message.caption}" if kind else message.caption
    if kind == "pdf" and message.document is not None:
        return f"[pdf] {message.document.file_name or 'document.pdf'}"
    if kind == "file" and message.document is not None:
        return f"[file] {message.document.file_name or 'file'}"
    if kind:
        return f"[{kind}]"
    return "[message]"


def quoted_context(message: Message) -> str:
    replied = message.reply_to_message
    if replied is None:
        return ""
    body = message_label(replied).strip() or "[message]"
    if body.startswith("Telegram user ") and "Pairing code:" in body:
        body = "[Gmail pairing code omitted]"
    if len(body) > QUOTE_LIMIT:
        body = body[: QUOTE_LIMIT - 1] + "…"
    return f"The user is replying to this message:\n---\n{body}\n---"


def forward_note(message: Message) -> str:
    origin = message.forward_origin
    if origin is None:
        return ""
    sender = getattr(origin, "sender_user", None)
    if sender is not None:
        name = sender.full_name or sender.username or "someone"
    elif getattr(origin, "sender_user_name", None):
        name = origin.sender_user_name
    else:
        chat = getattr(origin, "chat", None) or getattr(origin, "sender_chat", None)
        name = (chat.title if chat is not None else None) or "someone"
    return f"This message was forwarded from {name}."


def compose_text(message: Message, body: str, *, edited: bool = False) -> str:
    parts: list[str] = []
    forwarded = forward_note(message)
    if forwarded:
        parts.append(forwarded)
    if edited:
        parts.append("The user edited their message.")
    quote = quoted_context(message)
    if quote:
        parts.append(quote)
    text = body.strip()
    if text:
        parts.append(text)
    return "\n\n".join(parts)


def reaction_name(reaction: Any) -> str | None:
    emoji = getattr(reaction, "emoji", None)
    if isinstance(emoji, str) and emoji:
        return emoji
    kind = getattr(reaction, "type", None)
    if kind == "custom_emoji":
        return "a custom emoji"
    if kind == "paid":
        return "a paid star"
    return None


def added_emojis(old: Any, new: Any) -> list[str]:
    """Emojis present now that were not on the message before. Removals are ignored."""
    previous = [name for reaction in (old or []) if (name := reaction_name(reaction))]
    added: list[str] = []
    for reaction in new or []:
        name = reaction_name(reaction)
        if not name:
            continue
        if name in previous:
            previous.remove(name)
            continue
        if name not in added:
            added.append(name)
    return added


def speech_prompt(kind: str, transcript: str, caption: str) -> str:
    text = f"The user sent {kind}. This is the transcript:\n\n{transcript.strip()}"
    if caption.strip():
        text += f"\n\nThey also wrote:\n{caption.strip()}"
    return text
