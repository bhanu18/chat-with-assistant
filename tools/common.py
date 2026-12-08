"""Small helpers shared by the bot's tools."""

from __future__ import annotations

import functools
import inspect
import json
from collections.abc import Callable
from typing import Any


def fail(error: str, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "error": error, **extra}


def _json_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False, default=str)


def _stamp_json_tool(fn: Callable[..., Any], wrapped: Callable[..., Any]) -> None:
    wrapped.__signature__ = inspect.signature(fn).replace(return_annotation=str)  # type: ignore[attr-defined]
    annotations = dict(getattr(fn, "__annotations__", {}))
    annotations["return"] = str
    wrapped.__annotations__ = annotations


def json_tool(fn: Callable[..., Any]) -> Callable[..., Any]:
    """LangChain tools return text. These tools return dicts."""
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapped(*args: Any, **kwargs: Any) -> str:
            return _json_text(await fn(*args, **kwargs))

        _stamp_json_tool(fn, async_wrapped)
        return async_wrapped

    @functools.wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> str:
        return _json_text(fn(*args, **kwargs))

    _stamp_json_tool(fn, wrapped)
    return wrapped
