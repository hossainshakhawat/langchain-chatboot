"""Telemetry facade (TECH_STACK: AD6). The only way the application talks to a monitoring backend.

Call sites use ``current_telemetry().span(...)``; with monitoring off that is a shared no-op, so nothing branches on
"is Langfuse on". Three guarantees live here, in one place:

* **Redaction (the single choke point).** Metadata keys must be in ``METADATA_FIELDS`` and values must have the
  shape of their field (a count, a flag, a short name); anything else is dropped and counted. Content (questions,
  prompts, outputs, document text) goes through ``span.content`` only and is discarded unless ``capture_content``.
* **Failure isolation.** A backend that raises, hangs or fills up never fails, slows or changes a request: errors
  are swallowed and counted, in-flight spans are bounded (drop and count beyond ``queue_size``), flush and shutdown
  are time-bounded.
* **Sampling** is decided once per trace, at the root.

This module imports no monitoring SDK. The backend (``observability/langfuse_backend.py``) is built elsewhere.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import math
import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal, Protocol

import structlog

from agentic_rag.errors import ERROR_CODES, RagError

log = structlog.get_logger("agentic_rag.observability")

SpanKind = Literal["span", "generation", "embedding", "retriever"]

# ---------------------------------------------------------------- the allow-list (README: "what is sent")

_SHAPES: dict[str, re.Pattern[str]] = {
    "id": re.compile(r"^[0-9a-f]{4,32}$"),
    "task": re.compile(r"^r[0-9]{1,3}-[0-9]{1,3}$"),
    "enum": re.compile(r"^[a-z][a-z0-9_]{0,31}$"),
    "code": re.compile(r"^[A-Z][A-Z0-9_]{1,39}$"),
    "name": re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,99}$"),
}
_SPAN_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.]{0,63}$")
_FAILURES_BY_CODE = re.compile(r"^failures_[A-Z][A-Z0-9_]{1,39}$")

#: key -> shape. ``count`` int >= 0, ``number`` finite float or int >= 0, ``flag`` bool, the rest are string shapes.
METADATA_FIELDS: dict[str, str] = {
    # identity and structure
    "request_id": "id", "task_id": "task", "role": "enum", "provider": "enum",
    # outcome
    "status": "enum", "answer_mode": "enum", "deadline_hit": "enum", "error_code": "code", "error_type": "name",
    # model identity (names from configuration or the client object, never user data)
    "model": "name",
    # counts
    "attempts": "count", "hits": "count", "context_chunks": "count", "citations": "count",
    "planned_tasks": "count", "agents_total": "count", "agents_ok": "count", "agents_failed": "count",
    "agents_skipped": "count", "agents_timeout": "count", "rounds": "count", "input_tokens": "count",
    "output_tokens": "count", "llm_calls": "count", "question_chars": "count", "answer_chars": "count",
    "documents_seen": "count", "documents_ingested": "count", "documents_skipped": "count",
    "chunks_upserted": "count", "chunks_deleted": "count", "failures": "count",
    # numbers
    "latency_ms": "number", "top_score": "number", "timeout_s": "number",
    # flags
    "degraded": "flag", "plan_degraded": "flag", "tokens_estimated": "flag", "reset": "flag",
}  # fmt: skip
_COUNT_MAX = 10**12


def _valid(key: str, value: object) -> bool:
    shape = METADATA_FIELDS.get(key)
    if shape is None:
        return _FAILURES_BY_CODE.match(key) is not None and _is_count(value)
    if shape == "flag":
        return isinstance(value, bool)
    if shape == "count":
        return _is_count(value)
    if shape == "number":
        return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value) and value >= 0
    if not isinstance(value, str) or _SHAPES[shape].match(value) is None:
        return False
    return not (shape == "id" and _numeric(value))


def _numeric(value: str) -> bool:
    """True when a monitoring server that decodes string values as JSON would read ``value`` as a number."""
    try:
        float(value)
    except ValueError:
        return False
    return True


#: The levels a span may be given besides the default; ``ERROR`` is also what an exception sets.
SPAN_LEVELS = frozenset({"WARNING", "ERROR"})

#: The status strings this code sets besides an error code: the whole list a span's status text can come from.
STATUS_TEXTS = frozenset({"degraded", "extractive_fallback", "documents_failed", "child_error", "exception"})


def is_status_text(value: object) -> bool:
    """A span's status text is a known error code (``BUDGET_EXCEEDED``) or a known status string (``degraded``).

    Never prose, never content: a value that merely has the shape of a code or a lowercase word is not enough.
    """
    return isinstance(value, str) and (value in STATUS_TEXTS or value in ERROR_CODES)


def is_valid_metadata(key: str, value: object) -> bool:
    """True when ``key`` is an allow-listed metadata field and ``value`` has the shape of that field."""
    return _valid(key, value)


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _COUNT_MAX


def content_text(value: Any, max_chars: int) -> str:
    """Render captured content as text, bounded. Only called when ``capture_content`` is on."""
    text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    return text if len(text) <= max_chars else text[:max_chars] + "…"


# ---------------------------------------------------------------- protocols


class SpanHandle(Protocol):
    def set(self, **attrs: Any) -> None: ...

    def content(self, *, input: Any = None, output: Any = None) -> None: ...  # noqa: A002

    def level(self, level: str, message: str | None = None) -> None: ...


class Telemetry(Protocol):
    enabled: bool
    capture_content: bool

    def span(self, name: str, *, kind: SpanKind = "span", **attrs: Any) -> Any: ...

    def stats(self) -> dict[str, int | bool]: ...

    def flush(self) -> None: ...

    def shutdown(self) -> None: ...


class Backend(Protocol):
    """What the facade needs from a monitoring client. Handles are opaque."""

    def bind(self, sink: Callable[[int, bool], None]) -> None: ...

    def start(self, name: str, kind: str, parent: Any, attrs: dict[str, Any]) -> Any: ...

    def update(
        self,
        handle: Any,
        attrs: dict[str, Any],
        *,
        input: Any = None,  # noqa: A002
        output: Any = None,
        error: bool = False,
        level: str | None = None,
        status_message: str | None = None,
    ) -> None: ...

    def end(self, handle: Any) -> None: ...

    def flush(self, timeout_s: float) -> None: ...

    def shutdown(self, timeout_s: float) -> None: ...

    def abandon(self) -> None: ...  # stop waiting for the server: later exports fail at once


# ---------------------------------------------------------------- no-op


class _NoopSpan:
    __slots__ = ()

    def set(self, **attrs: Any) -> None:
        return None

    def content(self, *, input: Any = None, output: Any = None) -> None:  # noqa: A002
        return None  # a callable is never evaluated

    def level(self, level: str, message: str | None = None) -> None:
        return None


NOOP_SPAN = _NoopSpan()
_ZERO_STATS: dict[str, int | bool] = {
    "enabled": False, "capture_content": False, "spans_started": 0, "spans_exported": 0, "export_failures": 0,
    "spans_dropped": 0, "traces_sampled_out": 0, "redacted_fields": 0, "errors": 0, "flush_timeouts": 0, "pending": 0,
}  # fmt: skip


class _NoopContext:
    __slots__ = ()

    def __enter__(self) -> _NoopSpan:
        return NOOP_SPAN

    def __exit__(self, *exc: object) -> None:
        return None  # never swallows the body's exception


_NOOP_CONTEXT = _NoopContext()


class NoopTelemetry:
    enabled = False
    capture_content = False

    def span(self, name: str, *, kind: SpanKind = "span", **attrs: Any) -> _NoopContext:
        return _NOOP_CONTEXT

    def stats(self) -> dict[str, int | bool]:
        return dict(_ZERO_STATS)

    def flush(self) -> None:
        return None

    def shutdown(self) -> None:
        return None


NOOP = NoopTelemetry()
_TELEMETRY: contextvars.ContextVar[Telemetry] = contextvars.ContextVar("agentic_rag_telemetry", default=NOOP)


def current_telemetry() -> Telemetry:
    return _TELEMETRY.get()


@contextmanager
def use_telemetry(telemetry: Telemetry) -> Iterator[Telemetry]:
    """Make ``telemetry`` the current instance for this context (and every task created inside it)."""
    token = _TELEMETRY.set(telemetry)
    try:
        yield telemetry
    finally:
        _TELEMETRY.reset(token)


# ---------------------------------------------------------------- the guarded facade


class _Node:
    """One open span. ``root`` is the trace's root node (itself, for a root); ``errors`` counts the descendants of a
    root that ended in an error; ``marked`` says the span already has an explicit level."""

    __slots__ = ("errors", "handle", "marked", "root")

    def __init__(self, handle: Any, root: _Node | None = None) -> None:
        self.handle = handle
        self.root: _Node = root or self
        self.errors = 0
        self.marked = False


_DROPPED = _Node(None)  # the marker for "this subtree is not recorded"
_CURRENT: contextvars.ContextVar[_Node | None] = contextvars.ContextVar("agentic_rag_span", default=None)


class _Span:
    __slots__ = ("_node", "_tel")

    def __init__(self, tel: GuardedTelemetry, node: _Node) -> None:
        self._tel, self._node = tel, node

    def set(self, **attrs: Any) -> None:
        self._tel._update(self._node, attrs)

    def content(self, *, input: Any = None, output: Any = None) -> None:  # noqa: A002
        self._tel._content(self._node, input, output)

    def level(self, level: str, message: str | None = None) -> None:
        """Mark the span ``WARNING`` or ``ERROR`` with an optional status text (a code or an enum, never prose)."""
        self._tel._set_level(self._node, level, message)


class _WrittenOff:
    """Spans counted as dropped that the exporter may still report (``spans`` left, written off at ``when``)."""

    __slots__ = ("spans", "when")

    def __init__(self, spans: int, when: float) -> None:
        self.spans, self.when = spans, when


class GuardedTelemetry:
    enabled = True

    def __init__(
        self,
        backend: Backend,
        *,
        capture_content: bool = False,
        max_content_chars: int = 2000,
        queue_size: int = 1000,
        sample_rate: float = 1.0,
        flush_timeout_s: float = 2.0,
        reconcile_after_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        self._backend = backend
        self.capture_content = capture_content
        self._max_chars = max_content_chars
        self._queue_size = queue_size
        self._sample_rate = sample_rate
        self._flush_timeout_s = flush_timeout_s
        self._reconcile_after_s = reconcile_after_s
        self._clock = clock
        self._progress_at = clock()  # last time a closed span left the queue, or started waiting in it
        self._warned_lost = False
        self._written_off: deque[_WrittenOff] = deque()  # counted as dropped, may still be reported late
        self._rng = rng or random.Random()  # noqa: S311 - sampling, not security
        self._lock = threading.Lock()
        self._closed = False
        self._open = 0  # admitted, not yet ended
        self._pending = 0  # admitted and not yet reported exported or failed (includes open)
        self._warned_export = False
        self._n = dict.fromkeys(
            (
                "spans_started", "spans_exported", "export_failures", "spans_dropped", "traces_sampled_out",
                "redacted_fields", "errors", "flush_timeouts",
            ),
            0,
        )  # fmt: skip
        backend.bind(self.released)

    # ------------------------------------------------------------ counters

    def _count(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._n[name] += n

    def _error(self) -> None:  # the exception text is never kept: it may hold content
        self._count("errors")

    def stats(self) -> dict[str, int | bool]:
        lost = self._reconcile()
        self._warn_lost(lost)
        with self._lock:
            return {"enabled": True, "capture_content": self.capture_content, **self._n, "pending": self._pending}

    def _reconcile(self) -> int:
        """Write off closed spans that nobody reported for ``reconcile_after_s``: the SDK or OpenTelemetry swallowed
        them (a raising export filter, a lost batch) or the exporter is stalled. Without this the in-flight count
        only ever grows. They are counted once, as drops; a late report moves them back (see ``released``)."""
        with self._lock:
            if self._pending - self._open <= 0 or self._clock() - self._progress_at < self._reconcile_after_s:
                return 0
            return self._write_off_locked()

    def _write_off_locked(self) -> int:
        """Count every closed span that is still waiting as dropped (the caller holds the lock).

        Keeps ``started == exported + failed + dropped + pending``. The count is remembered so a report that arrives
        later for these spans subtracts them from ``spans_dropped`` instead of being counted a second time.
        """
        waiting = self._pending - self._open
        if waiting <= 0:
            return 0
        now = self._clock()
        self._pending = self._open
        self._n["spans_dropped"] += waiting
        self._written_off.append(_WrittenOff(waiting, now))
        self._progress_at = now
        return waiting

    def _warn_lost(self, lost: int) -> None:
        if lost and not self._warned_lost:
            self._warned_lost = True
            log.warning(
                "langfuse_spans_lost",
                spans=lost,
                note="spans were never reported as exported or failed and were counted as dropped; the monitoring "
                "server or the SDK is not accepting them; requests are not affected",
            )

    def released(self, n: int, ok: bool) -> None:
        """The backend reports ``n`` spans exported (ok) or lost in a failed export.

        The exporter reports the oldest spans first, so a report is applied to spans already written off first (they
        move from ``spans_dropped`` to exported or failed), then to spans still pending. Anything beyond the spans
        that exist is ignored: a duplicated report must not break the identity.
        """
        warn = False
        with self._lock:
            now = self._clock()
            while self._written_off and now - self._written_off[0].when > 4 * self._reconcile_after_s:
                self._written_off.popleft()  # never reported for a long time: lost for good, stays counted as dropped
            late = 0
            while self._written_off and late < n:
                take = min(self._written_off[0].spans, n - late)
                late += take
                self._written_off[0].spans -= take
                if self._written_off[0].spans == 0:
                    self._written_off.popleft()
            live = min(n - late, max(0, self._pending - self._open))
            self._pending -= live
            self._n["spans_dropped"] -= late
            self._n["spans_exported" if ok else "export_failures"] += late + live
            self._progress_at = now
            if not ok and not self._warned_export:
                self._warned_export = warn = True
        if warn:
            log.warning(
                "langfuse_export_failed",
                note="the monitoring server is unreachable or rejecting spans; requests are not affected; "
                "further failures are only counted (see /health or the shutdown summary)",
            )

    # ------------------------------------------------------------ redaction

    def _clean(self, attrs: Mapping[str, Any]) -> dict[str, Any]:
        clean: dict[str, Any] = {}
        dropped = 0
        for key, value in attrs.items():
            if value is None:  # absent, not rejected
                continue
            if _valid(key, value):
                clean[key] = value
            else:
                dropped += 1
        if dropped:
            self._count("redacted_fields", dropped)
        return clean

    # ------------------------------------------------------------ spans

    def span(self, name: str, *, kind: SpanKind = "span", **attrs: Any) -> Any:
        return self._span(name, kind, attrs)

    @contextmanager
    def _span(self, name: str, kind: SpanKind, attrs: dict[str, Any]) -> Iterator[Any]:
        node, handle = self._open_span(name, kind, attrs)
        token = _CURRENT.set(node)
        try:
            yield handle
        except BaseException as exc:
            self._fail(node, exc)
            raise
        finally:
            try:
                _CURRENT.reset(token)
            except ValueError:  # reset from another context: the marker simply stays until that context ends
                pass
            self._close(node)

    def _open_span(self, name: str, kind: SpanKind, attrs: dict[str, Any]) -> tuple[_Node, Any]:
        parent = _CURRENT.get()
        if self._closed or parent is _DROPPED:
            return _DROPPED, NOOP_SPAN
        if parent is None and self._sample_rate < 1.0 and self._rng.random() >= self._sample_rate:
            self._count("traces_sampled_out")
            return _DROPPED, NOOP_SPAN
        lost = self._reconcile()  # a leak must not close admission for good
        self._warn_lost(lost)
        with self._lock:
            if self._pending >= self._queue_size:
                self._n["spans_started"] += 1  # a refused span is still a span that was started, and it is dropped
                self._n["spans_dropped"] += 1
                return _DROPPED, NOOP_SPAN
            self._pending += 1
            self._open += 1
            self._n["spans_started"] += 1
        safe_name = name if _SPAN_NAME.match(name) else kind
        try:
            handle = self._backend.start(safe_name, kind, parent.handle if parent else None, self._clean(attrs))
        except Exception:  # noqa: BLE001 - monitoring must never fail a request
            self._error()
            self._release(opened=True)
            return _DROPPED, NOOP_SPAN
        node = _Node(handle, parent.root if parent else None)
        return node, _Span(self, node)

    def _release(self, *, opened: bool = False) -> None:
        """A span the backend refused: it will never be reported, so it is counted as dropped (not forgotten)."""
        with self._lock:
            if self._pending > 0:
                self._pending -= 1
                self._n["spans_dropped"] += 1
            if opened:
                self._open = max(0, self._open - 1)

    def _close(self, node: _Node) -> None:
        if node is _DROPPED:
            return
        with self._lock:
            if self._pending - self._open == 0:  # nothing was waiting: the clock for "no progress" starts now
                self._progress_at = self._clock()
            self._open = max(0, self._open - 1)
        if node is node.root and node.errors and not node.marked:
            # A span below this root ended in an error but the run itself was not marked: say so on the root.
            self._set_level(node, "WARNING", "child_error")
        try:
            self._backend.end(node.handle)
        except Exception:  # noqa: BLE001
            self._error()
            self._release()

    def _update(self, node: _Node, attrs: Mapping[str, Any], **content: Any) -> None:
        if node is _DROPPED or self._closed:
            return
        clean = self._clean(attrs)
        if not clean and not content:
            return
        try:
            self._backend.update(node.handle, clean, **content)
        except Exception:  # noqa: BLE001
            self._error()

    def _content(self, node: _Node, input: Any, output: Any) -> None:  # noqa: A002
        if not self.capture_content or node is _DROPPED:
            return  # nothing is evaluated or stored when content capture is off
        try:
            parts = {
                key: content_text(value() if callable(value) else value, self._max_chars)
                for key, value in (("input", input), ("output", output))
                if value is not None
            }
        except Exception:  # noqa: BLE001 - a content callable must not break the request
            self._error()
            return
        if parts:
            self._update(node, {}, **parts)

    def _set_level(self, node: _Node, level: str, message: str | None) -> None:
        if node is _DROPPED or self._closed:
            return
        if level not in SPAN_LEVELS:  # nothing but the two levels this code uses ever reaches the backend
            self._count("redacted_fields")
            return
        if message is not None and not is_status_text(message):
            self._count("redacted_fields")
            message = None
        try:
            self._backend.update(node.handle, {}, level=level, status_message=message)
        except Exception:  # noqa: BLE001
            self._error()
        node.marked = True

    def _fail(self, node: _Node, exc: BaseException) -> None:
        if node is _DROPPED:
            return
        if isinstance(exc, RagError):
            attrs: dict[str, Any] = {"error_code": exc.code}
        elif isinstance(exc, asyncio.CancelledError):
            attrs = {"error_code": "CANCELLED"}
        elif isinstance(exc, TimeoutError):
            attrs = {"error_code": "TIMEOUT"}
        else:
            attrs = {"error_type": type(exc).__name__}
        code = attrs.get("error_code")
        text = code if code is not None and is_status_text(code) else "exception"  # a code, or just "an exception"
        try:
            self._backend.update(node.handle, self._clean(attrs), error=True, status_message=text)
        except Exception:  # noqa: BLE001
            self._error()
        node.marked = True
        if node is not node.root:
            node.root.errors += 1  # the root reports "a span below me failed" unless it was marked on its own

    # ------------------------------------------------------------ lifecycle

    def _bounded(self, fn: Callable[[float], None], what: str) -> bool:
        outcome: dict[str, bool] = {}

        def run() -> None:
            try:
                fn(self._flush_timeout_s)
                outcome["ok"] = True
            except Exception:  # noqa: BLE001
                outcome["error"] = True

        worker = threading.Thread(target=run, name=f"telemetry-{what}", daemon=True)
        worker.start()
        worker.join(self._flush_timeout_s + 0.1)
        if worker.is_alive():
            self._count("flush_timeouts")
            log.warning("langfuse_flush_timeout", what=what, timeout_s=self._flush_timeout_s)
            return False
        if outcome.get("error"):
            self._error()
            return False
        return True

    def flush(self) -> None:
        if self._bounded(self._backend.flush, "flush"):
            with self._lock:
                # Everything handed over so far is now exported or failed (and reported). What is still waiting was
                # swallowed on the way: count it as dropped, do not forget it.
                self._write_off_locked()

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._bounded(self._backend.shutdown, "shutdown")
        # Whatever happened, stop waiting for the server: a stalled export must not keep the process alive.
        abandon = getattr(self._backend, "abandon", None)
        if abandon is not None:
            try:
                abandon()
            except Exception:  # noqa: BLE001
                self._error()
        with self._lock:
            self._write_off_locked()  # abandoned at exit: lost, so counted as dropped (not left as pending)
        log.info("observability_summary", **self.stats())
