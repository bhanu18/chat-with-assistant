"""The one in-flight Telegram turn. One worker runs one turn at a time."""

from __future__ import annotations

from model import Turn


_TURN: Turn | None = None


def set_turn(
    user_id: int | None,
    private: bool,
    profile: dict[str, str] | None,
) -> None:
    global _TURN
    _TURN = Turn(user_id, private, profile)


def clear_turn() -> None:
    global _TURN
    _TURN = None


def current_turn() -> Turn | None:
    return _TURN
