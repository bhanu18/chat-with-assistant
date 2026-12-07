from __future__ import annotations

import json
import threading
from pathlib import Path


class Allowlist:
    """Persisted set of Telegram user IDs allowed to chat with the bot.

    Owners from env are always allowed and can mutate the list.
    """

    def __init__(self, path: Path, owner_ids: set[int]) -> None:
        self._path = path
        self._owner_ids = set(owner_ids)
        self._lock = threading.Lock()
        self._users: set[int] = set()
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            self._users = set()
            self._save()
            return
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        self._users = {int(x) for x in raw.get("allowed_user_ids", [])}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"allowed_user_ids": sorted(self._users)}
        self._path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def is_owner(self, user_id: int) -> bool:
        return user_id in self._owner_ids

    def is_allowed(self, user_id: int) -> bool:
        return user_id in self._owner_ids or user_id in self._users

    def allow(self, user_id: int) -> bool:
        """Add a user. Returns True if newly added."""
        with self._lock:
            if user_id in self._owner_ids or user_id in self._users:
                return False
            self._users.add(user_id)
            self._save()
            return True

    def deny(self, user_id: int) -> bool:
        """Remove a user. Returns True if removed. Owners cannot be denied."""
        if user_id in self._owner_ids:
            return False
        with self._lock:
            if user_id not in self._users:
                return False
            self._users.discard(user_id)
            self._save()
            return True

    def list_users(self) -> dict[str, list[int]]:
        with self._lock:
            return {
                "owners": sorted(self._owner_ids),
                "allowed": sorted(self._users),
            }
