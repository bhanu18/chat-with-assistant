"""Host the local UI and its authenticated FastAPI routes on loopback."""

import argparse
import os
from pathlib import Path
import secrets
import socket
import time
import webbrowser

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
import uvicorn

from .access import Access
from .api import gmail

_FRONTEND = Path(__file__).resolve().parent
_ASSETS = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}
_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; "
                              "base-uri 'none'; form-action 'none'; object-src 'none'",
}


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=32)


def create_app(folder: Path, *, host: str, session: str | None = None) -> FastAPI:
    app = FastAPI(openapi_url=None, redirect_slashes=False)
    access = Access(folder, session)
    app.include_router(gmail.create_router(folder, host, access))

    @app.post("/api/login")
    async def login(req: Login):
        try:
            token = access.login(await gmail.consume(req.code))
        except gmail.GmailError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        if not token:
            return JSONResponse({"error": "This Telegram account no longer has access."}, status_code=403)
        return {"session": token}

    @app.post("/api/session")
    async def identity(request: Request):
        account = request.state.account
        return {"role": "admin" if account.admin else "user",
                "telegram": str(account.uid) if account.uid else None,
                "remaining": max(0, int(account.expires - time.monotonic()))}

    @app.post("/api/logout")
    async def logout(request: Request):
        access.sessions.pop(request.headers["x-session"], None)
        return {"ok": True}

    @app.middleware("http")
    async def local_session(request: Request, call_next):
        headers = request.headers
        if headers.get("host") != host:
            return Response(status_code=403, headers=_HEADERS)
        path = request.url.path
        public = request.method == "GET" and (path in _ASSETS or path == gmail.CALLBACK)
        access.purge()
        if not public:
            if headers.get("origin") != "http://" + host:
                return Response(status_code=403, headers=_HEADERS)
            if not (request.method == "POST" and path == "/api/login"):
                try:
                    account = access.get(headers.get("x-session", ""))
                except (OSError, ValueError, KeyError, TypeError):
                    account = None
                # New endpoints default to admin-only. Personal routes use the
                # authenticated identity, never a browser-selected account.
                if not account or (not account.admin and path not in {"/api/session", "/api/logout", "/api/gmail"}):
                    return Response(status_code=403, headers=_HEADERS)
                request.state.account = account
            if request.method == "POST":
                length = headers.get("content-length", "")
                if (not length.isdecimal() or len(length) > 5 or not 0 < int(length) <= 32768
                        or headers.get("content-type", "").split(";")[0].strip().lower() != "application/json"):
                    return JSONResponse({"error": "Invalid JSON request."}, status_code=400, headers=_HEADERS)
        try:
            response = await call_next(request)
        except Exception:
            # Keep private exception details out of responses and Uvicorn logs.
            response = JSONResponse({"error": "Could not process the local request."}, status_code=500)
        response.headers.update(_HEADERS)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # FastAPI's default validation response may include the rejected inputs.
        return JSONResponse({"error": "Invalid request."}, status_code=400)

    @app.get("/")
    @app.get("/app.js")
    @app.get("/style.css")
    async def asset(request: Request):
        return FileResponse(_FRONTEND / _ASSETS[request.url.path])

    return app


def launch(*, admin: bool = False) -> None:
    load_dotenv(_FRONTEND.parent / ".env")
    folder = Path(os.getenv("DATA_DIR", "./data")).expanduser().resolve()
    session = secrets.token_urlsafe(32) if admin else None
    with socket.create_server(("127.0.0.1", 0)) as listener:
        address, port = listener.getsockname()
        host = f"{address}:{port}"
        app = create_app(folder, host=host, session=session)
        config = uvicorn.Config(app, host=address, port=port, access_log=False, proxy_headers=False,
                                ws="none", log_level="warning")
        # The browser removes the session fragment before requesting connection data.
        if not webbrowser.open(f"http://{host}/" + (f"#{session}" if session else "")):
            raise SystemExit("Could not open a local browser.")
        print("UI open in your browser. Press Ctrl+C here to stop the local server.")
        try:
            uvicorn.Server(config).run(sockets=[listener])
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admin", action="store_true", help="Open a private local admin session without Telegram.")
    launch(admin=parser.parse_args().admin)
