"""Turn a Telegram upload into text or image blocks the model can read."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from telegram.ext import ContextTypes

from configs import (
    MAX_FILE_CHARS,
    MAX_IMAGE_BYTES,
    MAX_PDF_BYTES,
    MAX_UPLOAD_BYTES,
    MAX_VIDEO_BYTES,
    MAX_VOICE_BYTES,
    TEXT_MIME_TYPES,
    TEXT_SUFFIXES,
)

PDF_PAGE_LIMIT = 3
_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif"})
_IMAGE_MIMES = frozenset(
    {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/gif"}
)
_VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".webm", ".mkv", ".m4v"})
_AUDIO_SUFFIXES = frozenset({".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac", ".opus"})


def mime_of(mime_type: str | None) -> str:
    return (mime_type or "").split(";", 1)[0].strip().lower()


def is_text_upload(filename: str, mime_type: str | None) -> bool:
    suffix = Path(filename).suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return True
    if mime_type and (mime_type.startswith("text/") or mime_type in TEXT_MIME_TYPES):
        return True
    return False


def decode_text_file(data: bytes) -> str:
    if b"\x00" in data:
        raise ValueError("That file looks binary. Send a text file.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace")


def is_image_upload(filename: str, mime_type: str | None) -> bool:
    if Path(filename).suffix.lower() in _IMAGE_SUFFIXES:
        return True
    if mime_type and mime_of(mime_type) in _IMAGE_MIMES:
        return True
    return False


def sniff_image_mime(data: bytes) -> str | None:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return None


def image_message(data: bytes, mime: str, instruction: str) -> list[dict[str, Any]]:
    return images_message([(data, mime)], instruction or "Describe this image.")


def images_message(
    images: list[tuple[bytes, str]],
    instruction: str,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": instruction.strip() or "Describe this image."}]
    for data, mime in images:
        content.append(
            {
                "type": "image",
                "mime_type": mime,
                "base64": base64.b64encode(data).decode("ascii"),
            }
        )
    return content


def video_message(data: bytes, mime: str, instruction: str) -> list[dict[str, Any]]:
    question = instruction.strip() or "Describe this video."
    cleaned = mime_of(mime)
    safe_mime = cleaned if cleaned.startswith("video/") else "video/mp4"
    encoded = base64.b64encode(data).decode("ascii")
    return [
        {"type": "text", "text": question},
        {"type": "video_url", "video_url": {"url": f"data:{safe_mime};base64,{encoded}"}},
    ]


def read_pdf(data: bytes) -> tuple[str, list[bytes]]:
    """Return extracted text, or PNG pages when the PDF has no text layer."""
    from io import BytesIO

    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(BytesIO(data))
    except PdfReadError as exc:
        raise ValueError("That PDF could not be opened.") from exc
    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
        except Exception as exc:
            raise ValueError("That PDF is password-protected.") from exc
        if reader.is_encrypted and not unlocked:
            raise ValueError("That PDF is password-protected.")
    text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    if text:
        return text, []
    return "", render_pdf_pages(data)


def render_pdf_pages(data: bytes, limit: int = PDF_PAGE_LIMIT) -> list[bytes]:
    from io import BytesIO

    import pypdfium2 as pdfium

    try:
        document = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        raise ValueError("That PDF could not be opened.") from exc
    pages: list[bytes] = []
    try:
        count = min(limit, len(document))
        if count == 0:
            raise ValueError("That PDF has no pages.")
        for index in range(count):
            page = document[index]
            bitmap = page.render(scale=1.5)
            image = bitmap.to_pil()
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            pages.append(buffer.getvalue())
            bitmap.close()
            page.close()
    finally:
        document.close()
    return pages


def is_pdf_upload(filename: str, mime_type: str | None) -> bool:
    return Path(filename).suffix.lower() == ".pdf" or mime_of(mime_type) == "application/pdf"


def is_video_upload(filename: str, mime_type: str | None) -> bool:
    mime = mime_of(mime_type)
    return mime.startswith("video/") or Path(filename).suffix.lower() in _VIDEO_SUFFIXES


def is_audio_upload(filename: str, mime_type: str | None) -> bool:
    mime = mime_of(mime_type)
    return mime.startswith("audio/") or Path(filename).suffix.lower() in _AUDIO_SUFFIXES


def upload_kind(filename: str, mime_type: str | None) -> str:
    if is_pdf_upload(filename, mime_type):
        return "pdf"
    if is_image_upload(filename, mime_type):
        return "image"
    if is_video_upload(filename, mime_type):
        return "video"
    if is_audio_upload(filename, mime_type):
        return "audio"
    if is_text_upload(filename, mime_type):
        return "text"
    return ""


def upload_limit(kind: str) -> int:
    if kind == "pdf":
        return MAX_PDF_BYTES
    if kind == "image":
        return MAX_IMAGE_BYTES
    if kind == "video":
        return MAX_VIDEO_BYTES
    if kind == "audio":
        return MAX_VOICE_BYTES
    return MAX_UPLOAD_BYTES


def too_large_text(kind: str, filename: str) -> str:
    if kind == "pdf":
        return "That PDF is too large. The limit is 15 MB."
    if kind == "image":
        return "That image is too large. The limit is 8 MB."
    if kind == "video":
        return "That video is too large. The limit is 20 MB."
    if kind == "audio":
        return "That audio file is too large."
    return f"{filename} is too large. The limit is 1 MB of text."


def file_prompt(filename: str, body: str, instruction: str) -> str:
    note = ""
    if len(body) > MAX_FILE_CHARS:
        body = body[:MAX_FILE_CHARS]
        note = f" (first {MAX_FILE_CHARS} characters)"
    question = instruction or "Read the file and respond."
    return (
        f"{question}\n\n"
        f"--- file: {filename}{note} ---\n"
        f"{body}\n"
        "--- end file ---"
    )


async def download_telegram_file(context: ContextTypes.DEFAULT_TYPE, file_id: str) -> bytes:
    telegram_file = await context.bot.get_file(file_id)
    return bytes(await telegram_file.download_as_bytearray())
