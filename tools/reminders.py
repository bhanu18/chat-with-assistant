"""One-shot reminders for the Telegram chat that asked for them."""

from __future__ import annotations

import json
import logging
import os
import secrets
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from tools.profile import active_timezone

logger = logging.getLogger(__name__)

MAX_REMINDER_TEXT = 500
MAX_PENDING_REMINDERS = 20
MAX_REMINDER_MINUTES = 60 * 24 * 366

_LOCK = threading.Lock()
_DATA_DIR: Path | None = None
_ACTIVE_CHAT_ID: ContextVar[int | None] = ContextVar("telegram_chat", default=None)


def configure_reminders(data_dir: Path) -> None:
    global _DATA_DIR
    _DATA_DIR = data_dir


def set_active_chat(chat_id: int | None) -> None:
    _ACTIVE_CHAT_ID.set(chat_id)


def active_chat_id() -> int | None:
    """The chat whose turn is running, or null when no turn is active."""
    return _ACTIVE_CHAT_ID.get()


def _path() -> Path:
    if _DATA_DIR is None:
        raise RuntimeError("Reminders are not configured for this process.")
    return _DATA_DIR / "reminders.json"


def _read_reminders() -> list[dict[str, Any]]:
    path = _path()
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("reminders", [])
    return [row for row in rows if isinstance(row, dict)]


def _lock_handle(handle: Any) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)


def _unlock_handle(handle: Any) -> None:
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def _file_lock() -> Iterator[None]:
    """Hold reminders.lock across a read-modify-write so the bot and worker cannot clobber each other."""
    path = _path().with_name("reminders.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    locked = False
    try:
        _lock_handle(handle)
        locked = True
        yield
    finally:
        if locked:
            _unlock_handle(handle)
        handle.close()


def _write_reminders(rows: list[dict[str, Any]]) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps({"reminders": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _as_minutes(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, bool):
        raise ValueError("in_minutes must be an integer of at least 1.")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int) or value < 1 or value > MAX_REMINDER_MINUTES:
        raise ValueError(
            f"in_minutes must be an integer from 1 to {MAX_REMINDER_MINUTES}."
        )
    return value


def resolve_due(
    in_minutes: int | None,
    at_local: str | None,
    *,
    now: datetime | None = None,
    zone: ZoneInfo | None = None,
) -> datetime:
    """One of a delay from now, or a clock time. HH:MM rolls to the next day.

    zone is the user's timezone. None means this PC's local clock.
    """
    if zone is not None:
        current = now.astimezone(zone) if now is not None else datetime.now(zone)
    else:
        current = now or datetime.now().astimezone()
    minutes = _as_minutes(in_minutes)
    clock = (at_local or "").strip()
    if (minutes is None) == (not clock):
        raise ValueError("Pass exactly one of in_minutes or at_local.")
    if minutes is not None:
        return current + timedelta(minutes=minutes)
    parsed: datetime | None = None
    date_given = False
    for fmt in ("%Y-%m-%d %H:%M", "%H:%M"):
        try:
            parsed = datetime.strptime(clock, fmt)
            date_given = fmt.startswith("%Y")
            break
        except ValueError:
            continue
    if parsed is None:
        raise ValueError("at_local must be HH:MM or YYYY-MM-DD HH:MM.")
    if date_given:
        due = parsed.replace(second=0, microsecond=0, tzinfo=current.tzinfo)
        if due <= current:
            raise ValueError("That time is already past.")
        return due
    due = current.replace(
        hour=parsed.hour, minute=parsed.minute, second=0, microsecond=0
    )
    if due <= current:
        due += timedelta(days=1)
    return due


def _active_chat() -> int:
    chat_id = _ACTIVE_CHAT_ID.get()
    if chat_id is None:
        raise ValueError("No active chat. Reminders can only be set from a Telegram message.")
    return chat_id


def _reminder_view(row: dict[str, Any]) -> dict[str, Any]:
    due = datetime.fromisoformat(str(row["due_at"]))
    return {
        "id": row["id"],
        "text": row["text"],
        "due_local": due.strftime("%Y-%m-%d %H:%M"),
        "due_at": due.isoformat(),
    }


def pending_due(now: datetime | None = None) -> list[dict[str, Any]]:
    current = now or datetime.now().astimezone()
    with _LOCK:
        due: list[dict[str, Any]] = []
        for row in _read_reminders():
            if row.get("status") != "pending":
                continue
            try:
                when = datetime.fromisoformat(str(row.get("due_at")))
            except ValueError:
                logger.warning("skipping reminder with a bad due_at: %s", row.get("id"))
                continue
            if when <= current:
                due.append(dict(row))
        return due


def set_reminder(
    text: str,
    in_minutes: int | None = None,
    at_local: str | None = None,
) -> dict[str, Any]:
    """Schedule a one-shot reminder in this Telegram chat.
    Use in_minutes for a delay from now, an integer of at least 1.
    Use at_local for a clock time: HH:MM, or YYYY-MM-DD HH:MM.
    In a private chat that clock is the user's timezone. Otherwise it is this PC's local time.
    Pass exactly one of those. Confirm the due_local time in the result.
    """
    body = (text or "").strip()
    if not body:
        return {"ok": False, "error": "Reminder text is empty."}
    if len(body) > MAX_REMINDER_TEXT:
        return {
            "ok": False,
            "error": f"Reminder text is longer than {MAX_REMINDER_TEXT} characters.",
        }
    try:
        chat_id = _active_chat()
        due = resolve_due(in_minutes, at_local, zone=active_timezone())
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    with _LOCK, _file_lock():
        rows = _read_reminders()
        pending = [
            row
            for row in rows
            if row.get("status") == "pending" and row.get("chat_id") == chat_id
        ]
        if len(pending) >= MAX_PENDING_REMINDERS:
            return {
                "ok": False,
                "error": f"This chat already has {MAX_PENDING_REMINDERS} pending reminders.",
            }
        taken = {str(row.get("id")) for row in rows}
        reminder_id = secrets.token_hex(4)
        while reminder_id in taken:
            reminder_id = secrets.token_hex(4)
        row = {
            "id": reminder_id,
            "chat_id": chat_id,
            "text": body,
            "due_at": due.isoformat(),
            "status": "pending",
        }
        rows.append(row)
        _write_reminders(rows)
    view = _reminder_view(row)
    view["ok"] = True
    return view


def list_reminders() -> dict[str, Any]:
    """List pending reminders for this Telegram chat, soonest first."""
    try:
        chat_id = _active_chat()
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    with _LOCK:
        rows = [
            row
            for row in _read_reminders()
            if row.get("status") == "pending" and row.get("chat_id") == chat_id
        ]
    views = []
    for row in rows:
        try:
            views.append(_reminder_view(row))
        except ValueError:
            continue
    views.sort(key=lambda item: str(item["due_at"]))
    return {"ok": True, "count": len(views), "reminders": views}


def cancel_reminder(reminder_id: str) -> dict[str, Any]:
    """Cancel one pending reminder in this Telegram chat by its id."""
    wanted = (reminder_id or "").strip()
    if not wanted:
        return {"ok": False, "error": "reminder_id is empty."}
    try:
        chat_id = _active_chat()
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    with _LOCK, _file_lock():
        rows = _read_reminders()
        for row in rows:
            if (
                row.get("id") == wanted
                and row.get("chat_id") == chat_id
                and row.get("status") == "pending"
            ):
                row["status"] = "cancelled"
                _write_reminders(rows)
                return {"ok": True, "id": wanted, "status": "cancelled"}
    return {"ok": False, "error": f"No pending reminder '{wanted}' in this chat."}


def mark_reminder_sent(reminder_id: str) -> None:
    with _LOCK, _file_lock():
        rows = _read_reminders()
        for row in rows:
            if row.get("id") == reminder_id and row.get("status") == "pending":
                row["status"] = "sent"
                _write_reminders(rows)
                return
