"""Short-lived browser identities for the loopback server."""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import secrets
import time

from configs.settings import split_ids


@dataclass
class Session:
    uid: int | None
    admin: bool
    expires: float = field(default_factory=lambda: time.monotonic() + 1800)
    flow: dict = field(default_factory=dict)


class Access:
    def __init__(self, folder: Path, local_admin: str | None):
        self.owners = split_ids(os.getenv("OWNER_TELEGRAM_IDS", ""))
        self.allowlist = folder / "allowed_users.json"
        self.sessions: dict[str, Session] = {}
        if local_admin:
            self.sessions[local_admin] = Session(None, True)

    def users(self) -> set[int]:
        try:
            data = json.loads(self.allowlist.read_text(encoding="utf-8"))
            return {int(uid) for uid in data["allowed_user_ids"]}
        except FileNotFoundError:
            return set()

    def login(self, uid: int) -> str | None:
        admin = uid in self.owners
        if not admin and uid not in self.users():
            return None
        token = secrets.token_urlsafe(32)
        self.sessions[token] = Session(uid, admin)
        return token

    def purge(self):
        now = time.monotonic()
        for token, session in list(self.sessions.items()):
            if session.expires <= now:
                del self.sessions[token]
            elif session.flow and session.flow["expires"] <= now:
                session.flow = {}

    def get(self, token: str) -> Session | None:
        session = self.sessions.get(token)
        if session and not session.admin and session.uid not in self.users():
            del self.sessions[token]
            return None
        return session
