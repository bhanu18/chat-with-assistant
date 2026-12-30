"""One JSON line per tool call, under logs/tool_calls.jsonl."""

from __future__ import annotations

import functools
import inspect
import json
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("tools.calls")

_ARG_LIMIT = 500
_RESULT_LIMIT = 400
_LOCK = threading.Lock()
_PATH: Path | None = None


def configure_tool_log(log_dir: Path | None = None) -> None:
    """Create the project logs directory (or an explicit override)."""
    global _PATH
    directory = log_dir if log_dir is not None else Path(__file__).resolve().parents[1] / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    _PATH = directory / "tool_calls.jsonl"


def log_call(tool: Any) -> Any:
    """Wrap a function or a LangChain tool so each run is logged."""
    func = getattr(tool, "func", None)
    coroutine = getattr(tool, "coroutine", None)
    name = getattr(tool, "name", None)
    if isinstance(name, str) and (callable(func) or callable(coroutine)):
        if callable(func):
            tool.func = _sync_wrapper(name, func)
        if callable(coroutine):
            tool.coroutine = _async_wrapper(name, coroutine)
        return tool
    if inspect.iscoroutinefunction(tool):
        return _async_wrapper(getattr(tool, "__name__", "tool"), tool)
    if callable(tool):
        return _sync_wrapper(getattr(tool, "__name__", "tool"), tool)
    return tool


def _sync_wrapper(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            _record(name, args, kwargs, ok=False, started=started, error=exc)
            raise
        _record(name, args, kwargs, ok=True, started=started, result=result)
        return result

    return wrapped


def _async_wrapper(name: str, fn: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    @functools.wraps(fn)
    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            result = await fn(*args, **kwargs)
        except Exception as exc:
            _record(name, args, kwargs, ok=False, started=started, error=exc)
            raise
        _record(name, args, kwargs, ok=True, started=started, result=result)
        return result

    return wrapped


def _record(
    name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    ok: bool,
    started: float,
    result: Any = None,
    error: BaseException | None = None,
) -> None:
    # Imported here: the tools package imports this module while it loads.
    from tools.reminders import active_chat_id

    from model.retries import active_metrics
    from agents.email_context import EMAIL

    payload = result
    if isinstance(result, str):
        try:
            payload = json.loads(result)
        except (ValueError, RecursionError):
            payload = None
    if isinstance(payload, dict) and payload.get("ok") is False:
        ok = False
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    chat_id = active_chat_id()
    row: dict[str, Any] = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "chat_id": chat_id,
        "tool": name,
        "args": _clip(_call_args(args, kwargs), _ARG_LIMIT),
        "ok": ok,
        "ms": elapsed_ms,
    }
    turn = active_metrics.get()
    if turn:
        row.update(turn_id=turn.turn_id, elapsed_ms=round((time.monotonic() - turn.started) * 1000))
    if name == "run_code" and isinstance(payload, dict):
        row.update({k: payload[k] for k in ("attempt", "attempt_kind", "category") if k in payload})
    if name in EMAIL:
        row.pop("args")
        if isinstance(payload, dict):
            for field in ("results", "messages"):
                if isinstance(payload.get(field), list):
                    row["count"] = len(payload[field])
    elif error is None:
        row["result"] = _clip_text(_as_text(result), _RESULT_LIMIT)
    else:
        row["error"] = _clip_text(str(error), _RESULT_LIMIT)
    logger.info(
        "tool %s chat=%s ok=%s %dms",
        name,
        chat_id if chat_id is not None else "null",
        str(ok).lower(),
        elapsed_ms,
    )
    if _PATH is None:
        return
    line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
    with _LOCK:
        _PATH.parent.mkdir(parents=True, exist_ok=True)
        with _PATH.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()


def _call_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    if kwargs:
        return dict(kwargs)
    if len(args) == 1 and isinstance(args[0], dict):
        return dict(args[0])
    if args:
        return {"args": list(args)}
    return {}


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except TypeError:
        return str(value)


def _clip(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return _clip_text(value, limit)
    if isinstance(value, dict):
        return {str(key): _clip(item, limit) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clip(item, limit) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _clip_text(str(value), limit)


def _clip_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"
