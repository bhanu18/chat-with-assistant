"""The one in-flight Telegram turn. One worker runs one turn at a time."""

from __future__ import annotations

from model import Turn
from contextvars import ContextVar


_TURN: ContextVar[Turn | None] = ContextVar("telegram_turn", default=None)


def set_turn(
    user_id: int | None,
    private: bool,
    profile: dict[str, str] | None,
) -> None:
    _TURN.set(Turn(user_id, private, profile))


def clear_turn() -> None:
    _TURN.set(None)


def current_turn() -> Turn | None:
    return _TURN.get()
