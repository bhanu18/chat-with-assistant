"""Run a restricted calculation interpreter in a time-limited subprocess."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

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
    If ok is false, say the calculation failed and do not invent the result."""
    source = str(code or "")
    if not source.strip():
        return fail("code is empty")
    if len(source) > _CODE_MAX_CHARS:
        return fail(f"code is longer than {_CODE_MAX_CHARS} characters")
    try:
        sandbox = _sandbox()
    except RuntimeError as exc:
        return fail(str(exc))
    try:
        completed = subprocess.run(
            [sys.executable, "-I", str(_RUNNER)],
            input=source,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_CODE_TIMEOUT_SEC,
            cwd=sandbox,
            env={key: value for key, value in os.environ.items() if key.upper() in {"SYSTEMROOT", "WINDIR"}},
            check=False,
        )
    except subprocess.TimeoutExpired:
        return fail(f"code timed out after {_CODE_TIMEOUT_SEC} seconds")
    except OSError as exc:
        return fail(str(exc))

    raw = (completed.stdout or "").strip()
    if not raw:
        detail = (completed.stderr or "").strip() or f"code exited {completed.returncode}"
        return fail(detail[:500])
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return fail("sandbox returned an unreadable result", stdout=raw[:500])
    if not isinstance(payload, dict):
        return fail("sandbox returned an unexpected result")
    return payload
