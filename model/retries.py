"""Mutable state shared only by the child tasks of one agent invocation."""
import asyncio
import hashlib
import io
import json
import time
import tokenize
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Awaitable, Callable

FINAL_RESERVE = 180
FINAL_LIMIT = 768


def fingerprint(source: str) -> bytes:
    # Ignore layout and comments, retaining literals, statement boundaries and
    # indentation. Never run a compiler or evaluate model input in the worker.
    normalized = source.replace("\r\n", "\n").replace("\r", "\n")
    if len(source) <= 8000:
        try:
            tokens = [(t.type, t.string if t.type != tokenize.NEWLINE else "")
                      for t in tokenize.generate_tokens(io.StringIO(normalized).readline)
                      if t.type not in (tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER)]
            normalized = json.dumps(tokens)
        except (SyntaxError, tokenize.TokenError, ValueError):
            pass
    return hashlib.sha256(normalized.encode("utf-8", "surrogatepass")).digest()


@dataclass
class RetryPolicy:
    consecutive_limit: int = 3
    total_limit: int = 5
    duplicate_limit: int = 2
    attempts: int = 0
    failures: int = 0
    validation_failures: int = 0
    consecutive: int = 0
    duplicates: int = 0
    rejected: dict[bytes, dict] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def exhausted(self):
        return (self.consecutive >= self.consecutive_limit or self.failures >= self.total_limit
                or self.duplicates >= self.duplicate_limit)

    async def dispatch(self, key: bytes, execute: Callable[[], Awaitable[dict]], cutoff: float) -> dict:
        # Parallel tool calls must observe the previous result before dispatch.
        async with self.lock:
            self.attempts += 1
            if self.exhausted or time.monotonic() >= cutoff:
                result = dict(ok=False, category="retry_limit", error="Calculation stopped.",
                              hint="Finish with verified findings only.")
                kind = "blocked"
            elif key in self.rejected:
                self.duplicates += 1
                result = self.rejected[key]
                kind = "duplicate"
            else:
                kind = "correction" if self.consecutive else "initial"
                try:
                    async with asyncio.timeout(cutoff - time.monotonic()):
                        result = await execute()
                except TimeoutError:
                    result = dict(ok=False, category="timeout", error="Calculation deadline reached.",
                                  hint="Report what remains unresolved.")
                if result["ok"]:
                    self.consecutive = 0
                else:
                    if result["category"] == "invalid_input":
                        self.validation_failures += 1
                    self.failures += 1
                    self.consecutive += 1
                    if result["category"] not in {"timeout", "unavailable"}:
                        self.rejected[key] = result
            return {**result, "attempt": self.attempts, "attempt_kind": kind,
                    "stop": self.exhausted or time.monotonic() >= cutoff}


@dataclass
class TurnMetrics:
    started: float
    deadline: float
    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    policies: dict[str, RetryPolicy] = field(default_factory=lambda: {"run_code": RetryPolicy()})
    inference_calls: int = 0
    summary_inference_calls: int = 0
    redundant_summaries_skipped: int = 0
    summary_ms: int = 0
    history_calls_removed: int = 0
    artifact_budget_errors: int = 0
    final_started: float | None = None
    fallback: bool = False
    finish_reason: str = ""

    @property
    def cutoff(self):
        return self.deadline - FINAL_RESERVE

    def report(self):
        now = time.monotonic()
        calc = self.policies["run_code"]
        return dict(stage="turn", turn_id=self.turn_id, elapsed_ms=round((now-self.started)*1000),
                    inference_calls=self.inference_calls, calculator_failures=calc.failures,
                    calculator_validation_failures=calc.validation_failures,
                    summary_inference_calls=self.summary_inference_calls, summary_ms=self.summary_ms,
                    redundant_summaries_skipped=self.redundant_summaries_skipped,
                    history_calls_removed=self.history_calls_removed, artifact_budget_errors=self.artifact_budget_errors,
                    duplicates_prevented=calc.duplicates, calculator_attempts=calc.attempts,
                    finalization_ms=round((now-self.final_started)*1000) if self.final_started is not None else None,
                    finalization_reason=self.finish_reason, fallback=int(self.fallback))


active_metrics: ContextVar[TurnMetrics | None] = ContextVar("active_metrics", default=None)
