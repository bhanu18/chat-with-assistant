"""Who may talk to the bot. Owners come from the environment. Everyone else is a file."""

from __future__ import annotations

import json
from pathlib import Path

from telegram import Update
from telegram.constants import ParseMode

OWNER_IDS: set[int] = set()
ALLOWED_USERS: set[int] = set()
ALLOWLIST_PATH: Path | None = None


def load_allowlist(path: Path) -> set[int]:
    if not path.exists():
        save_allowlist(path, set())
        return set()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(x) for x in raw.get("allowed_user_ids", [])}


def save_allowlist(path: Path, users: set[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"allowed_user_ids": sorted(users)}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def configure_allowlist(owner_ids: set[int], path: Path) -> None:
    """Remember the owners and load data/allowed_users.json."""
    global OWNER_IDS, ALLOWED_USERS, ALLOWLIST_PATH
    OWNER_IDS = set(owner_ids)
    ALLOWLIST_PATH = path
    ALLOWED_USERS = load_allowlist(path)


def is_owner(user_id: int) -> bool:
    return user_id in OWNER_IDS


def is_allowed(user_id: int) -> bool:
    return user_id in OWNER_IDS or user_id in ALLOWED_USERS


def allow_user(user_id: int) -> bool:
    global ALLOWED_USERS
    if user_id in OWNER_IDS or user_id in ALLOWED_USERS:
        return False
    ALLOWED_USERS = set(ALLOWED_USERS)
    ALLOWED_USERS.add(user_id)
    assert ALLOWLIST_PATH is not None
    save_allowlist(ALLOWLIST_PATH, ALLOWED_USERS)
    return True


def deny_user(user_id: int) -> bool:
    global ALLOWED_USERS
    if user_id in OWNER_IDS or user_id not in ALLOWED_USERS:
        return False
    ALLOWED_USERS = set(ALLOWED_USERS)
    ALLOWED_USERS.discard(user_id)
    assert ALLOWLIST_PATH is not None
    save_allowlist(ALLOWLIST_PATH, ALLOWED_USERS)
    return True


def list_users() -> dict[str, list[int]]:
    return {
        "owners": sorted(OWNER_IDS),
        "allowed": sorted(ALLOWED_USERS),
    }


async def require_allowed(update: Update) -> bool:
    user = update.effective_user
    if user is None:
        return False
    if is_allowed(user.id):
        return True
    if update.message:
        await update.message.reply_text(
            "You are not allowed to use this bot. Ask the owner to /allow your Telegram user id.\n"
            f"Your id: `{user.id}`",
            parse_mode=ParseMode.MARKDOWN,
        )
    return False

async def require_owner(update: Update) -> bool:
    user = update.effective_user
    if user is None:
        return False
    if is_owner(user.id):
        return True
    if update.message:
        await update.message.reply_text("Only the bot owner can run this command.")
    return False
