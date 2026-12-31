"""Execution policy: usage and budgets, deadlines, guarded model calls, retries (AGENT: Execution policy)."""

from __future__ import annotations

import asyncio
import random
import secrets
import threading
import time
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

import httpx
import structlog

from agentic_rag.errors import BudgetExceeded, RagError
from agentic_rag.observability import current_telemetry
from agentic_rag.types import AgentResult, ErrorInfo, Usage

T = TypeVar("T")

log = structlog.get_logger("agentic_rag.runtime")
TRANSIENT_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
TRANSIENT_NAME_SUFFIXES = ("RateLimitError", "APIConnectionError", "APITimeoutError")


def new_request_id() -> str:
    """12 hex characters that cannot be read as a number.

    The first character is a letter (a to f), so a monitoring server that decodes string values as JSON never turns
    an id such as ``965152243e52`` into the float 9.65152243e+60 (QA issue #11).
    """
    return secrets.choice("abcdef") + secrets.token_hex(6)[:11]


# ---------------------------------------------------------------- usage and budget


class UsageTracker:
    """Per-query usage. Tokens are estimated (chars/4) when a response carries none."""

    def __init__(self, max_tokens: int) -> None:
        self.max_tokens = max_tokens
        self._lock = threading.Lock()
        self._input = 0
        self._output = 0
        self._calls = 0
        self.by_role: dict[str, int] = {}

    def total_tokens(self) -> int:
        return self._input + self._output

    def check_budget(self) -> None:
        """Before a call: a spent budget (used >= max) leaves nothing to start another call with."""
        if self.total_tokens() >= self.max_tokens:
            raise BudgetExceeded({"max_tokens_per_request": self.max_tokens, "used": self.total_tokens()})

    def check_overrun(self) -> None:
        """After a call: the maximum is inclusive, so only used > max is an overrun (same error as ``check_budget``)."""
        if self.total_tokens() > self.max_tokens:
            raise BudgetExceeded({"max_tokens_per_request": self.max_tokens, "used": self.total_tokens()})

    def record(self, role: str, result: object, est_tokens: int = 0) -> tuple[int, int, bool]:
        """Add one call to the totals. Returns ``(input_tokens, output_tokens, estimated)`` for this call."""
        if isinstance(result, dict) and "raw" in result:  # structured output with include_raw
            result = result["raw"]
        meta = getattr(result, "usage_metadata", None)
        estimated = not meta
        if meta:
            tokens_in = int(meta.get("input_tokens", 0))
            tokens_out = int(meta.get("output_tokens", 0))
        else:
            content = getattr(result, "content", None)
            tokens_in = est_tokens
            tokens_out = len(content) // 4 if isinstance(content, str) else 0
        with self._lock:
            self._input += tokens_in
            self._output += tokens_out
            self._calls += 1
            self.by_role[role] = self.by_role.get(role, 0) + 1
        return tokens_in, tokens_out, estimated

    def snapshot(self) -> Usage:
        with self._lock:
            return Usage(input_tokens=self._input, output_tokens=self._output, llm_calls=self._calls)


# ---------------------------------------------------------------- deadlines and run context


class Deadline:
    """Soft and hard request deadlines over an injectable clock."""

    def __init__(self, soft_s: float, hard_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.soft_s, self.hard_s, self.clock = soft_s, hard_s, clock
        self.started = clock()

    def elapsed(self) -> float:
        return self.clock() - self.started

    def soft_passed(self) -> bool:
        return self.elapsed() >= self.soft_s

    def hard_remaining(self) -> float:
        return max(0.0, self.hard_s - self.elapsed())


@dataclass
class Gates:
    """Model-server gate [M2.1]. M1 runs with ``gates=None``; the parameter keeps callers stable."""

    llm: asyncio.Semaphore


@dataclass
class RunContext:
    """Per-query context. ``progress`` is a plain list that survives graph cancellation."""

    request_id: str
    tracker: UsageTracker
    deadline: Deadline
    gates: Gates | None = None
    progress: list[AgentResult] = field(default_factory=list)


# ---------------------------------------------------------------- guarded calls


def _output_text(result: object) -> str:
    """What a model call produced, as text. Only evaluated when content capture is on."""
    if isinstance(result, dict) and "raw" in result:
        result = result["raw"]
    content = getattr(result, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(result, list):  # an embedding vector: not text worth keeping
        return f"<vector of {len(result)} floats>"
    return str(content if content is not None else "")


async def guarded_call(
    tracker: UsageTracker,
    gates: Gates | None,
    role: str,
    fn: Callable[[], Awaitable[T]],
    *,
    timeout_s: float | None,
    est_tokens: int = 0,
    model: str | None = None,
    provider: str | None = None,
    describe_input: Callable[[], Any] | None = None,
) -> T:
    """The only way code calls a model: budget check, optional gate, timeout, usage record.

    One span per call (``llm.<role>`` or ``embed``) reports the budget, timeout and usage that are enforced here;
    ``model``, ``provider`` and ``describe_input`` only feed monitoring (content only when capture is on).
    """
    embedding = role == "embed"
    with current_telemetry().span(
        "embed" if embedding else f"llm.{role}",
        kind="embedding" if embedding else "generation",
        role=role,
        model=model,
        provider=provider,
        timeout_s=timeout_s,
    ) as span:
        if describe_input is not None:
            span.content(input=describe_input)
        tracker.check_budget()
        async with gates.llm if gates else nullcontext():
            tracker.check_budget()
            async with asyncio.timeout(timeout_s):
                result = await fn()
        tokens_in, tokens_out, estimated = tracker.record(role, result, est_tokens)
        span.set(input_tokens=tokens_in, output_tokens=tokens_out, tokens_estimated=estimated)
        span.content(output=lambda: _output_text(result))
        return result


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError | httpx.TransportError | ConnectionError):
        return True
    if getattr(exc, "status_code", None) in TRANSIENT_STATUS:
        return True
    return type(exc).__name__.endswith(TRANSIENT_NAME_SUFFIXES)


def error_info(exc: BaseException) -> ErrorInfo:
    """A safe error description: unknown exceptions never leak their message (it may hold document text)."""
    if isinstance(exc, RagError):
        return ErrorInfo(code=exc.code, message=exc.message, details=exc.details)
    status = getattr(exc, "status_code", None)
    if (
        is_transient(exc)
        or status is not None
        or isinstance(exc, httpx.HTTPError | OSError)
    ):
        details: dict[str, Any] = {"error_type": type(exc).__name__}
        if isinstance(status, int):
            details["status_code"] = status
        return ErrorInfo(
            code="UPSTREAM_MODEL_ERROR",
            message="The local model server failed or did not answer in time.",
            details=details,
        )
    return ErrorInfo(code="INTERNAL", message="An internal error occurred.", details={"error_type": type(exc).__name__})


# ---------------------------------------------------------------- retries


@dataclass
class PolicyOutcome(Generic[T]):
    status: Literal["ok", "failed", "timeout"]
    value: T | None = None
    error: ErrorInfo | None = None
    attempts: int = 0


async def run_with_policy(
    fn: Callable[[], Awaitable[T]],
    *,
    max_attempts: int,
    initial_backoff_s: float,
    max_backoff_s: float,
    jitter: bool,
    is_transient: Callable[[BaseException], bool] = is_transient,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: random.Random | None = None,
    request_id: str | None = None,
) -> PolicyOutcome[T]:
    """Retry transient failures. No gate, no timeout of its own. ``BudgetExceeded`` and cancellation pass through.

    ``request_id`` names the query in the retry log line, so overlapping queries can be told apart; an ingest run
    gets its id from the logging context instead.
    """
    rng = rng or random.Random()  # noqa: S311 - jitter, not security
    who = {} if request_id is None else {"request_id": request_id}
    last: Exception | None = None
    attempts = 0
    while attempts < max_attempts:
        attempts += 1
        try:
            return PolicyOutcome("ok", await fn(), None, attempts)
        except BudgetExceeded:
            raise
        except Exception as exc:  # noqa: BLE001 - classified below
            last = exc
            if not is_transient(exc) or attempts >= max_attempts:
                break
            delay = min(max_backoff_s, initial_backoff_s * 2 ** (attempts - 1))
            log.warning(
                "retry_scheduled",
                **who,
                attempt=attempts,
                max_attempts=max_attempts,
                error_code=error_info(exc).code,
                error_type=type(exc).__name__,
                delay_s=round(delay, 3),
            )  # never the message: it may hold document text
            await sleep(rng.uniform(0, delay) if jitter else delay)
    assert last is not None
    status: Literal["failed", "timeout"] = "timeout" if isinstance(last, TimeoutError) else "failed"
    return PolicyOutcome(status, None, error_info(last), attempts)
