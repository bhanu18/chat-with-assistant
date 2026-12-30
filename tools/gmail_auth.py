"""Shared by the local consent UI and the worker. No model-facing credentials."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import time
from pathlib import Path

import httpx
from cryptography.fernet import Fernet, InvalidToken
from filelock import FileLock

READ = "https://www.googleapis.com/auth/gmail.readonly"
COMPOSE = "https://www.googleapis.com/auth/gmail.compose"
TOKEN_URL = "https://oauth2.googleapis.com/token"
BASE = "https://gmail.googleapis.com/gmail/v1/users/me"
RECONNECT = "Reconnect Gmail using /gmail and Connections in the local frontend."


class GmailError(Exception):
    """Only fixed, public messages may be used here."""


def settings():
    client = os.getenv("GMAIL_CLIENT_ID", "").strip()
    secret = os.getenv("GMAIL_CLIENT_SECRET", "").strip()
    if not client or not secret:
        raise GmailError("Gmail is not configured. Set GMAIL_CLIENT_ID and GMAIL_CLIENT_SECRET.")
    try:
        cipher = Fernet(os.getenv("GMAIL_TOKEN_ENCRYPTION_KEY", "").strip().encode())
    except ValueError:
        raise GmailError("Configure a valid GMAIL_TOKEN_ENCRYPTION_KEY.") from None
    return client, secret, cipher


def directory(folder: Path, uid: int) -> Path:
    if type(uid) is not int or uid <= 0:
        raise GmailError("Gmail requires a private Telegram user.")
    return folder / "gmail" / str(uid)


def protected_chat(folder: Path, uid: int) -> bool:
    # The folder persists after disconnect because checkpoints persist too.
    try:
        directory(folder, uid).stat()
    except FileNotFoundError:
        return False
    return True


def connection(folder: Path, uid: int) -> dict | None:
    path = directory(folder, uid) / "default.enc"
    try:
        encrypted = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        record = json.loads(settings()[2].decrypt(encrypted))
        if record["uid"] == uid and record["version"] == 1:
            return record
    except (InvalidToken, ValueError, KeyError, TypeError):
        pass
    raise GmailError("Cannot unlock Gmail credentials. Check the encryption key.")


def replace(folder: Path, uid: int, previous: str | None, data: dict | None):
    root = directory(folder, uid)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "connection.lock"), timeout=5):
        current = connection(folder, uid)
        if (current or {}).get("id") != previous:
            raise GmailError("The connection changed. Pair again.")
        path = root / "default.enc"
        if data is None:
            path.unlink(missing_ok=True)
        else:
            record = dict(data, uid=uid, id=secrets.token_hex(16), version=1)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(settings()[2].encrypt(json.dumps(record).encode()))
            tmp.replace(path)
        _cache.pop(uid, None)


# httpx normally logs the full request URL, including the private search query.
class _HideGoogle(logging.Filter):
    def filter(self, record):
        return not any(host in record.getMessage() for host in
                       ("gmail.googleapis.com", "oauth2.googleapis.com"))


logging.getLogger("httpx").addFilter(_HideGoogle())


async def exchange(client: httpx.AsyncClient, **params) -> dict:
    client_id, secret, _ = settings()
    try:
        response = await client.post(TOKEN_URL, data={
            "client_id": client_id, "client_secret": secret, **params,
        })
        if response.status_code in (400, 401, 403):
            raise GmailError(RECONNECT)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, dict) and data.get("access_token"):
            return data
    except (httpx.HTTPError, ValueError):
        pass
    raise GmailError("Google authorization is unavailable. Try again later.")


_cache: dict[int, tuple[str, str, float]] = {}
_refresh_lock = asyncio.Lock()


class Mailbox:
    def __init__(self, folder: Path, uid: int, client: httpx.AsyncClient, expected=None):
        self.folder, self.uid, self.client = folder, uid, client
        self.record = connection(folder, uid)
        if not self.record:
            _cache.pop(uid, None)
            raise GmailError(RECONNECT)
        self.id = self.record["id"]
        if expected is not None and expected != self.id:
            raise GmailError("The Gmail connection changed. Prepare a new draft.")

    def check(self):
        if (connection(self.folder, self.uid) or {}).get("id") != self.id:
            _cache.pop(self.uid, None)
            raise GmailError(RECONNECT)

    async def access(self, rejected=None):
        async with _refresh_lock:
            self.check()
            cached = _cache.get(self.uid)
            if cached and cached[0] == self.id and cached[1] != rejected and cached[2] > time.monotonic():
                return cached[1]
            data = await exchange(self.client, grant_type="refresh_token",
                                  refresh_token=self.record["refresh_token"])
            self.check()
            token = data["access_token"]
            _cache[self.uid] = (self.id, token, time.monotonic() + int(data.get("expires_in", 3600)) - 60)
            return token

    async def request(self, path, *, params=None, draft=None):
        if draft is not None and (path != "/drafts" or COMPOSE not in self.record["scopes"]):
            raise GmailError("Enable drafts in Connections first.")
        token = await self.access()
        for attempt in range(2):
            try:
                headers = {"Authorization": "Bearer " + token}
                if draft is None:
                    response = await self.client.get(BASE + path, headers=headers, params=params)
                else:
                    response = await self.client.post(BASE + "/drafts", headers=headers, json=draft)
                match response.status_code:
                    case 401 if attempt == 0:
                        token = await self.access(rejected=token)
                        continue
                    case 401 | 403:
                        raise GmailError(RECONNECT)
                    case 429:
                        raise GmailError("Gmail is rate limited. Try again later.")
                    case 404:
                        raise GmailError("Gmail could not find that message or thread.")
                response.raise_for_status()
                result = response.json()
                if isinstance(result, dict):
                    self.check()
                    return result
            except (httpx.HTTPError, ValueError):
                break
        if draft is not None:
            raise GmailError("Save status unknown. Check Gmail Drafts before trying again.")
        raise GmailError("Could not read Gmail. Try again later.")
