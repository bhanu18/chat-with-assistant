"""Run a restricted calculation interpreter in a time-limited subprocess."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from model.retries import active_metrics, fingerprint
from logger import log_call
from tools.common import fail

_CODE_TIMEOUT_SEC = 5
_CODE_MAX_CHARS = 8_000
_SANDBOX: Path | None = None


def configure_sandbox(data_dir: Path) -> None:
    """Create data/sandbox and use it as the working directory for run_code."""
    global _SANDBOX
    folder = (data_dir / "sandbox").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    _SANDBOX = folder


def _sandbox() -> Path:
    if _SANDBOX is None:
        raise RuntimeError("The code sandbox is not configured for this process.")
    return _SANDBOX

_RUNNER = Path(__file__).with_name("calculator.py")


def run_code(code: str) -> dict[str, Any]:
    """Evaluate a restricted Python-like calculation, not arbitrary Python.
    Supports arithmetic, assignments, collections, indexing, single-loop list
    comprehensions, print, range, and basic numeric/collection functions.
    Use import math, import statistics, or import json for selected functions
    such as math.sqrt, statistics.mean, and json.loads/dumps. Other imports,
    object methods, definitions, files, network, and shell are unsupported.
    Print results for multi-statement calculations. Stops after 5 seconds.
    No bitwise operators, from-imports or tuple loop targets. On failure follow hint,
    change the calculation, never repeat it. If stop is true, report verified facts only."""
    return _calculate(str(code or ""))


def _failure(error, **extra):
    category, hint = "unavailable", "The calculator is unavailable. Report the missing result."
    if error.startswith("code timed out"):
        category, hint = "timeout", "Use a smaller calculation."
    elif error.startswith(("code is required", "code is empty", "code is longer")):
        category, hint = "invalid_input", "Supply 1 to 8000 characters of calculation code."
    return fail(error, category=category, hint=hint, **extra)


def invalid_code(source):
    if not isinstance(source, str):
        return _failure("code is required and must be a string")
    if not source.strip():
        return _failure("code is empty")
    if len(source) > _CODE_MAX_CHARS:
        return _failure(f"code is longer than {_CODE_MAX_CHARS} characters")


def _validate(source):
    if error := invalid_code(source):
        return error
    if _SANDBOX is None:
        return _failure("The code sandbox is not configured for this process.")


def _options():
    return dict(cwd=_sandbox(), env={k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "WINDIR"}})


def _calculate(source: str):
    if error := _validate(source):
        return error
    try:
        completed = subprocess.run(
            [sys.executable, "-I", str(_RUNNER)],
            input=source,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_CODE_TIMEOUT_SEC,
            **_options(),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _failure(f"code timed out after {_CODE_TIMEOUT_SEC} seconds")
    except OSError as exc:
        return _failure(str(exc))

    return _decode(completed.stdout, completed.stderr, completed.returncode)


def _decode(stdout, stderr, returncode):
    raw = (stdout or "").strip()
    if not raw:
        detail = (stderr or "").strip() or f"code exited {returncode}"
        return _failure(detail[:500])
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return _failure("sandbox returned an unreadable result", stdout=raw[:500])
    if not isinstance(payload, dict):
        return _failure("sandbox returned an unexpected result")
    return payload


async def _execute(source: str) -> dict:
    if error := _validate(source):
        return error
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", str(_RUNNER), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, **_options())
        try:
            async with asyncio.timeout(_CODE_TIMEOUT_SEC):
                stdout, stderr = await proc.communicate(source.encode("utf-8", "replace"))
        finally:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
    except TimeoutError:
        return _failure(f"code timed out after {_CODE_TIMEOUT_SEC} seconds")
    except OSError as exc:
        return _failure(str(exc))
    return _decode(stdout.decode("utf-8", "replace"), stderr.decode("utf-8", "replace"), proc.returncode)


@functools.wraps(run_code)
async def async_run_code(code: str) -> dict:
    return await dispatch_calculation({"code": code})


@log_call
@functools.wraps(run_code)
async def rejected_calculation(**arguments):
    """Log calls rejected before the registered tool's schema validation."""
    return await dispatch_calculation(arguments)


async def dispatch_calculation(arguments: dict) -> dict:
    source = arguments.get("code")
    error = invalid_code(source)

    async def execute():
        return error or await _execute(source)

    turn = active_metrics.get()
    if turn is None:
        return await execute()
    if isinstance(source, str):
        key = fingerprint(source)
    else:
        raw = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
        key = b"invalid:" + hashlib.sha256(raw.encode()).digest()
    return await turn.policies["run_code"].dispatch(key, execute, turn.cutoff)
