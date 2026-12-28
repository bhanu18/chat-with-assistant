"""Current date and clock time for the active Telegram turn."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tools.common import fail
from tools.profile import DEFAULT_TIMEZONE, active_timezone


def zone_or_default(name: str | None) -> ZoneInfo:
    """IANA zone, or Asia/Bangkok when the name is missing or unknown."""
    text = str(name or "").strip() or DEFAULT_TIMEZONE
    try:
        return ZoneInfo(text)
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        return ZoneInfo(DEFAULT_TIMEZONE)


def today_in(timezone_name: str) -> tuple[str, str]:
    """Weekday and ISO date in the given timezone. Stable for a calendar day."""
    now = datetime.now(zone_or_default(timezone_name))
    return now.strftime("%A"), now.date().isoformat()


def default_zone() -> ZoneInfo:
    """Private chats use the profile zone. Other chats use Asia/Bangkok."""
    zone = active_timezone()
    return zone if zone is not None else ZoneInfo(DEFAULT_TIMEZONE)


def resolve_zone(name: str | None) -> ZoneInfo:
    """Explicit IANA name, or the active default. Raises ValueError when invalid."""
    if name is None or not str(name).strip():
        return default_zone()
    text = str(name).strip()
    try:
        return ZoneInfo(text)
    except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
        raise ValueError(f"{text} is not a timezone.") from exc


def get_current_time(timezone: str | None = None) -> dict[str, Any]:
    """Return the current date, weekday, local time, ISO-8601 timestamp, and timezone.
    Call this when the user asks for the time, the date, or the day of the week.
    Leave timezone empty to use the user's timezone. When none is set, it is Asia/Bangkok.
    timezone: optional IANA name such as Asia/Tokyo or UTC.
    If ok is false, say the lookup failed and do not invent the time."""
    try:
        zone = resolve_zone(timezone)
    except ValueError as exc:
        return fail(str(exc), timezone=str(timezone).strip() if timezone is not None else "")
    now = datetime.now(zone).replace(microsecond=0)
    return {
        "ok": True,
        "date": now.date().isoformat(),
        "weekday": now.strftime("%A"),
        "time": now.strftime("%H:%M:%S"),
        "iso": now.isoformat(),
        "timezone": zone.key,
    }
