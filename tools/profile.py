"""Structured profile for one Telegram user. Tools and the prompt read it."""

from __future__ import annotations

import json
import logging
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from deepagents.backends.utils import create_file_data

from tools.memory import PROFILE_PATH, ensure_user_memory, user_namespace
from tools.turn import current_turn, set_turn

logger = logging.getLogger(__name__)

DEFAULT_TIMEZONE = "Asia/Bangkok"
DEFAULT_CURRENCY = "THB"
TONES = ("short", "normal", "detailed")
FORMALITIES = ("casual", "polite")
UNIT_SYSTEMS = ("metric", "imperial")
_TEXT_LIMITS = {"name": 80, "language": 40, "home_place": 80}
_FIELDS = (
    "name",
    "language",
    "tone",
    "formality",
    "timezone",
    "currency",
    "units",
    "home_place",
)

_STORE: Any = None


def configure_profile(store: Any) -> None:
    """Remember the worker's memory store. One worker, one store."""
    global _STORE
    _STORE = store


def _store() -> Any:
    if _STORE is None:
        raise RuntimeError("Profile storage is not ready.")
    return _STORE


def _file_text(value: Any) -> str:
    content = value.get("content") if isinstance(value, dict) else None
    if isinstance(content, list):
        return "".join(part for part in content if isinstance(part, str))
    if isinstance(content, str):
        return content
    return ""


def _validate_field(key: str, value: str) -> str:
    if key in _TEXT_LIMITS:
        text = " ".join(str(value).split())
        limit = _TEXT_LIMITS[key]
        if not text:
            raise ValueError(f"{key} is empty.")
        if len(text) > limit:
            raise ValueError(f"{key} must be {limit} characters or fewer.")
        return text
    if key == "tone":
        tone = str(value).strip().lower()
        if tone not in TONES:
            raise ValueError("tone must be short, normal, or detailed.")
        return tone
    if key == "formality":
        formality = str(value).strip().lower()
        if formality not in FORMALITIES:
            raise ValueError("formality must be casual or polite.")
        return formality
    if key == "units":
        units = str(value).strip().lower()
        if units not in UNIT_SYSTEMS:
            raise ValueError("units must be metric or imperial.")
        return units
    if key == "timezone":
        name = str(value).strip()
        try:
            return ZoneInfo(name).key
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"{name} is not a timezone.") from exc
    if key == "currency":
        letters = "".join(ch for ch in str(value).upper() if ch.isalpha())
        if len(letters) != 3:
            raise ValueError("currency must be a 3-letter code such as THB or USD.")
        return letters
    raise ValueError(f"Unknown profile field {key}.")


def apply_update(
    current: dict[str, str],
    changes: dict[str, str | None],
) -> dict[str, str]:
    """Merge the fields the user stated. Blank values are ignored."""
    provided = {
        key: value
        for key, value in changes.items()
        if key in _FIELDS and value is not None and str(value).strip()
    }
    if not provided:
        raise ValueError("Pass a field to update.")
    updated = dict(current)
    for key, value in provided.items():
        updated[key] = _validate_field(key, str(value))
    return updated


def render_profile(profile: dict[str, str]) -> str:
    """Lines for the private-chat prompt. Only fields that are set are included."""
    lines: list[str] = []
    name = profile.get("name")
    if name:
        lines.append(f"The user's name is {name}.")
    language = profile.get("language")
    if language:
        lines.append(f"Reply in {language}.")
    tone = profile.get("tone")
    if tone == "short":
        lines.append("Keep replies short.")
    elif tone == "normal":
        lines.append("Use a normal reply length.")
    elif tone == "detailed":
        lines.append("Give a detailed reply.")
    formality = profile.get("formality")
    if formality == "casual":
        lines.append("Use a casual tone.")
    elif formality == "polite":
        lines.append("Stay polite.")
    timezone = profile.get("timezone")
    if timezone:
        lines.append(f"Timezone: {timezone}.")
    currency = profile.get("currency")
    if currency:
        lines.append(f"Currency: {currency}.")
    units = profile.get("units")
    if units == "imperial":
        lines.append("Use imperial units.")
    elif units == "metric":
        lines.append("Use metric units.")
    home = profile.get("home_place")
    if home:
        lines.append(
            f"Home place: {home}. Use it when they ask for the weather and name no place."
        )
    return "\n".join(lines)


def active_profile() -> dict[str, str] | None:
    """Set fields for this private turn, or None when the turn is not private."""
    turn = current_turn()
    if turn is None or not turn.private:
        return None
    return dict(turn.profile or {})


def profile_lines() -> str:
    profile = active_profile()
    if not profile:
        return ""
    return render_profile(profile)


def prompt_timezone(fallback: str) -> str:
    """Timezone named in the prompt. A group keeps the fallback."""
    profile = active_profile()
    if profile is None:
        return fallback
    zone = profile.get("timezone")
    return zone or fallback


def active_timezone() -> ZoneInfo | None:
    """Private chats use the profile zone, default Asia/Bangkok. Groups use the PC clock."""
    profile = active_profile()
    if profile is None:
        return None
    name = profile.get("timezone") or DEFAULT_TIMEZONE
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        return ZoneInfo(DEFAULT_TIMEZONE)


async def read_profile(store: Any, user_id: int) -> dict[str, str]:
    """Return the saved fields. A missing or unreadable file means no fields are set."""
    item = await store.aget(user_namespace(user_id), PROFILE_PATH)
    if item is None:
        return {}
    text = _file_text(item.value)
    if not text.strip():
        return {}
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.warning("Could not read profile for %s: %s", user_id, exc)
        return {}
    if not isinstance(raw, dict):
        return {}
    profile: dict[str, str] = {}
    for key in _FIELDS:
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            profile[key] = value.strip()
    return profile


async def write_profile(store: Any, user_id: int, profile: dict[str, str]) -> None:
    await store.aput(
        user_namespace(user_id),
        PROFILE_PATH,
        create_file_data(json.dumps(profile, ensure_ascii=False)),
    )


async def prepare_turn(user_id: int | None, private: bool) -> None:
    """Load this sender's profile, and create their fact file the first time."""
    if not private or not isinstance(user_id, int):
        set_turn(None, False, None)
        return
    store = _STORE
    profile: dict[str, str] = {}
    if store is not None:
        await ensure_user_memory(store, user_id)
        profile = await read_profile(store, user_id)
    set_turn(user_id, True, profile)


async def update_profile(
    name: str | None = None,
    language: str | None = None,
    tone: str | None = None,
    formality: str | None = None,
    timezone: str | None = None,
    currency: str | None = None,
    units: str | None = None,
    home_place: str | None = None,
) -> dict[str, Any]:
    """Save this person's profile. Use this for their name, reply language,
    tone (short, normal, or detailed), formality (casual or polite),
    timezone (an IANA name such as Asia/Bangkok), currency (a 3-letter code),
    units (metric or imperial), or home place.
    Pass only the fields they stated. Confirm the subject and the fact in one sentence.
    This is only saved in a private chat."""
    turn = current_turn()
    if turn is None or not turn.private or not isinstance(turn.user_id, int):
        return {"ok": False, "error": "Profile is only saved in a private chat."}
    if _STORE is None:
        return {"ok": False, "error": "Profile storage is not ready."}
    current = dict(turn.profile or {})
    try:
        updated = apply_update(
            current,
            {
                "name": name,
                "language": language,
                "tone": tone,
                "formality": formality,
                "timezone": timezone,
                "currency": currency,
                "units": units,
                "home_place": home_place,
            },
        )
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    await write_profile(_STORE, turn.user_id, updated)
    set_turn(turn.user_id, True, updated)
    return {"ok": True, "profile": updated}


__all__ = [
    "active_profile",
    "active_timezone",
    "apply_update",
    "configure_profile",
    "prepare_turn",
    "profile_lines",
    "prompt_timezone",
    "render_profile",
    "update_profile",
    "write_profile",
]
