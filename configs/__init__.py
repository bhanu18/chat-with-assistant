"""Load the project .env, then the bot settings."""

from dotenv import load_dotenv

load_dotenv()

from configs.settings import (  # noqa: E402
    GENERATION_TIMEOUT_SEC,
    MAX_FILE_CHARS,
    MAX_IMAGE_BYTES,
    MAX_PDF_BYTES,
    MAX_PREDICTION_ROUNDS,
    MAX_UPLOAD_BYTES,
    MAX_VIDEO_BYTES,
    MAX_VIDEO_SECONDS,
    MAX_VOICE_BYTES,
    MAX_VOICE_SECONDS,
    REMINDER_POLL_SEC,
    TELEGRAM_MAX_MESSAGE,
    TEXT_MIME_TYPES,
    TEXT_SUFFIXES,
    load_config,
)

__all__ = [
    "GENERATION_TIMEOUT_SEC",
    "MAX_FILE_CHARS",
    "MAX_IMAGE_BYTES",
    "MAX_PDF_BYTES",
    "MAX_PREDICTION_ROUNDS",
    "MAX_UPLOAD_BYTES",
    "MAX_VIDEO_BYTES",
    "MAX_VIDEO_SECONDS",
    "MAX_VOICE_BYTES",
    "MAX_VOICE_SECONDS",
    "REMINDER_POLL_SEC",
    "TELEGRAM_MAX_MESSAGE",
    "TEXT_MIME_TYPES",
    "TEXT_SUFFIXES",
    "load_config",
]
