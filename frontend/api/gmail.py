"""Pair a Telegram user with a Google desktop grant on the loopback UI."""
import base64
import hashlib
import os
import secrets
import time
from pathlib import Path
from typing import Literal
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis
from redis.exceptions import RedisError

from jobs.gmail import pairing_key
from tools.gmail_auth import BASE, COMPOSE, READ, GmailError, connection, exchange, replace, settings
from ..access import Access

CALLBACK = "/api/gmail/callback"


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["status", "read", "compose", "confirm", "disconnect"]
    flow: str = Field("", max_length=64)


async def consume(code: str):
    url = os.getenv("REDIS_URL", "").strip()
    if not url:
        raise GmailError("Configure REDIS_URL for the local frontend.")
    try:
        async with Redis.from_url(url, decode_responses=True, socket_connect_timeout=3,
                                  socket_timeout=3) as client:
            value = await client.getdel(pairing_key(code))
            if value and value.isdecimal() and int(value) > 0:
                return int(value)
    except (ValueError, RedisError):
        raise GmailError("Pairing unavailable. Check Redis and the Telegram bot.") from None
    raise GmailError("Invalid or expired code. Request a new code with /gmail.")


def mask(address):
    name, _, domain = address.partition("@")
    return name[:1] + "•••@" + domain


def create_router(folder: Path, host: str, access: Access):
    router = APIRouter()
    redirect = "http://" + host + CALLBACK

    @router.post("/api/connections")
    def inventory():
        # Include remaining grants after a user is denied. Empty directories
        # survive disconnect solely for tracing protection.
        allowed = access.users() | access.owners
        linked = {int(path.parent.name) for path in (folder / "gmail").glob("*/default.enc")
                  if path.parent.name.isdecimal() and int(path.parent.name) > 0}
        rows = []
        for uid in sorted(allowed | linked):
            row = {"telegram": str(uid), "role": "admin" if uid in access.owners else "user",
                   "allowed": uid in allowed, "address": "", "status": "disconnected"}
            try:
                record = connection(folder, uid)
                if record:
                    row.update(address=mask(record["email"]),
                               status="drafts" if COMPOSE in record["scopes"] else "read")
            except (GmailError, OSError, KeyError, TypeError):
                row.update(status="unavailable")
            rows.append(row)
        return {"accounts": rows}

    @router.post("/api/gmail")
    async def manage(req: Action, request: Request):
        account = request.state.account
        uid = account.uid
        if uid is None:
            return JSONResponse({"error": "Sign in with Telegram to manage your Gmail."}, status_code=403)
        try:
            old = connection(folder, uid)
            if req.action == "status" and not req.flow:
                account.flow = {"uid": uid, "key": secrets.token_urlsafe(32),
                                "previous": (old or {}).get("id"), "expires": time.monotonic() + 600}
            elif not account.flow or account.flow["key"] != req.flow:
                raise GmailError("This connection request expired. Refresh and try again.")
            flow = account.flow
            if (old or {}).get("id") != flow["previous"]:
                raise GmailError("Connection changed. Refresh and try again.")
            if req.action in ("read", "compose"):
                if req.action == "compose" and not old:
                    raise GmailError("Connect a read-only account first.")
                scopes = [READ] + ([COMPOSE] if req.action == "compose" else [])
                verifier = secrets.token_urlsafe(64)
                challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
                flow.pop("pending", None)
                flow.update(state=secrets.token_urlsafe(32), verifier=verifier, scopes=scopes)
                return {"url": "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode({
                    "client_id": settings()[0], "redirect_uri": redirect, "response_type": "code",
                    "scope": " ".join(scopes), "state": flow["state"], "access_type": "offline",
                    "prompt": "select_account consent", "code_challenge": challenge,
                    "code_challenge_method": "S256",
                })}
            if req.action in ("confirm", "disconnect"):
                if req.action == "confirm" and not flow.get("pending"):
                    raise GmailError("Complete Google consent first.")
                data = flow["pending"] if req.action == "confirm" else None
                replace(folder, uid, flow["previous"], data)
                account.flow = {}
                return {"saved": bool(data)}
            pending = flow.get("pending")
            return {"flow": flow["key"], "telegram": str(uid), "address": mask(old["email"]) if old else "",
                    "compose": bool(old and COMPOSE in old["scopes"]),
                    "pending": pending["email"] if pending else "",
                    "drafts": bool(pending and COMPOSE in pending["scopes"])}
        except GmailError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @router.get(CALLBACK)
    async def callback(state: str = "", code: str = ""):
        flow = next((s.flow for s in access.sessions.values() if state and
                     secrets.compare_digest(s.flow.get("state", "").encode(), state.encode())), None)
        if flow is None:
            return JSONResponse({"error": "Invalid or expired OAuth state."}, status_code=400)
        flow.pop("state")
        verifier = flow.pop("verifier")
        scopes = flow["scopes"]
        failed = RedirectResponse("/?gmail=failed", status_code=303)
        if not code:
            return failed
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                grant = await exchange(client, code=code, code_verifier=verifier, redirect_uri=redirect,
                                       grant_type="authorization_code")
                if not grant.get("refresh_token") or not set(scopes) <= set(grant["scope"].split()):
                    return failed
                profile = await client.get(BASE + "/profile", headers={
                    "Authorization": "Bearer " + grant["access_token"]})
                profile.raise_for_status()
                address = profile.json()["emailAddress"]
                if not address or "@" not in address or flow["scopes"] is not scopes:
                    return failed
                if COMPOSE in scopes:
                    old = connection(folder, flow["uid"])
                    if not old or address.casefold() != old["email"].casefold():
                        return failed
                flow["pending"] = {"email": address, "scopes": scopes, "refresh_token": grant["refresh_token"]}
        except (GmailError, KeyError, ValueError, TypeError, httpx.HTTPError):
            return failed
        return RedirectResponse("/?gmail=confirm", status_code=303)

    return router
