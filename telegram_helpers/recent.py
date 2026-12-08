"""Last 40 message texts per chat, so a reaction can name the message it landed on."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

QUOTE_LIMIT = 2000
_RECENT_LIMIT = 40
_RECENT: dict[int, dict[int, str]] = {}
_RECENT_PATH: Path | None = None


def configure_recent(data_dir: Path) -> None:
    """Load data/recent.json. The file stays when the process stops."""
    global _RECENT_PATH, _RECENT
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "recent.json"
    _RECENT_PATH = path
    _RECENT = _load_recent(path)


def _load_recent(path: Path) -> dict[int, dict[int, str]]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.exception("could not read %s", path)
        return {}
    chats = raw.get("chats") if isinstance(raw, dict) else None
    if not isinstance(chats, dict):
        return {}
    loaded: dict[int, dict[int, str]] = {}
    for chat_key, messages in chats.items():
        if not isinstance(messages, dict):
            continue
        try:
            chat_id = int(chat_key)
        except (TypeError, ValueError):
            continue
        bucket: dict[int, str] = {}
        for message_key, text in messages.items():
            if not isinstance(text, str) or not text:
                continue
            try:
                message_id = int(message_key)
            except (TypeError, ValueError):
                continue
            bucket[message_id] = text
        if bucket:
            loaded[chat_id] = bucket
    return loaded


def _save_recent() -> None:
    path = _RECENT_PATH
    if path is None:
        return
    payload = {
        "chats": {
            str(chat_id): {
                str(message_id): text for message_id, text in messages.items()
            }
            for chat_id, messages in _RECENT.items()
        }
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def remember(chat_id: int, message_id: int, text: str) -> None:
    """Keep a short copy of a message so a later reaction can name it."""
    text = " ".join(text.split())
    if not text:
        return
    if len(text) > QUOTE_LIMIT:
        text = text[: QUOTE_LIMIT - 1] + "…"
    bucket = _RECENT.setdefault(chat_id, {})
    bucket.pop(message_id, None)
    bucket[message_id] = text
    while len(bucket) > _RECENT_LIMIT:
        del bucket[next(iter(bucket))]
    _save_recent()


def recall(chat_id: int, message_id: int) -> str | None:
    return _RECENT.get(chat_id, {}).get(message_id)
