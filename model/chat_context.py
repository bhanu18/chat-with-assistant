"""Context supplied to one agent run."""

from dataclasses import dataclass


@dataclass
class ChatContext:
    """Per-run facts the dynamic prompt adds. They are not stored on the user."""

    chat_id: int
    timezone: str
    user_id: int | None = None
    private: bool = False
