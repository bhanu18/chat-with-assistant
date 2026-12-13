"""Host the local UI and its authenticated FastAPI routes on loopback."""

import os
from pathlib import Path
import secrets
import socket
import webbrowser

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
import uvicorn

from .api import finetune

_FRONTEND = Path(__file__).resolve().parent
_ASSETS = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}
_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; "
                              "base-uri 'none'; form-action 'none'; object-src 'none'",
}


def create_app(folder: Path, *, host: str, session: str) -> FastAPI:
    app = FastAPI(openapi_url=None, redirect_slashes=False)
    app.include_router(finetune.create_router(folder))

    @app.middleware("http")
    async def local_session(request: Request, call_next):
        headers = request.headers
        if headers.get("host") != host:
            return Response(status_code=403, headers=_HEADERS)
        if request.method != "GET" or request.url.path not in _ASSETS:
            if (headers.get("origin") != "http://" + host
                    or not secrets.compare_digest(headers.get("x-session", "").encode(), session.encode())):
                return Response(status_code=403, headers=_HEADERS)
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


def launch() -> None:
    load_dotenv(_FRONTEND.parent / ".env")
    folder = Path(os.getenv("DATA_DIR", "./data")).expanduser().resolve()
    session = secrets.token_urlsafe(32)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        address, port = listener.getsockname()
        host = f"{address}:{port}"
        app = create_app(folder, host=host, session=session)
        config = uvicorn.Config(app, host=address, port=port, access_log=False, proxy_headers=False,
                                ws="none", log_level="warning")
        # The browser removes the fragment before requesting any conversation data.
        if not webbrowser.open(f"http://{host}/#{session}"):
            raise SystemExit("Could not open a local browser.")
        print("UI open in your browser. Press Ctrl+C here to stop the local server.")
        try:
            uvicorn.Server(config).run(sockets=[listener])
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    launch()
