"""Data for the one in-flight Telegram turn."""

from dataclasses import dataclass


@dataclass
class Turn:
    user_id: int | None
    private: bool
    profile: dict[str, str] | None
