"""R2-2, R2-3, R2-5: the accounting identity of the in-flight counters.

    spans_started == spans_exported + export_failures + spans_dropped + pending

holds after every step, whatever the exporter does: reports late, reports more than it was given, never reports
(spans swallowed by the SDK), or is abandoned at exit, and also when the queue is full (a span refused at admission
is counted as started and as dropped). Spans written off by the reconcile, by ``flush()`` or at
shutdown are counted once, as dropped; a late report for them moves them from ``spans_dropped`` to ``spans_exported``
(or ``export_failures``) instead of counting them twice.
"""

from __future__ import annotations

import random
from typing import Any

import pytest
import structlog

from agentic_rag.observability import GuardedTelemetry


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Scripted:
    """A backend that keeps ended spans in a FIFO until the test reports (or swallows) them."""

    def __init__(self) -> None:
        self.sink: Any = None
        self.queue: list[int] = []
        self.n = 0
        self.hang_shutdown = 0.0
        self.report_on_flush = False

    def bind(self, sink: Any) -> None:
        self.sink = sink

    def start(self, name: str, kind: str, parent: Any, attrs: dict[str, Any]) -> int:
        self.n += 1
        return self.n

    def update(self, handle: Any, attrs: dict[str, Any], **kw: Any) -> None:
        return None

    def end(self, handle: int) -> None:
        self.queue.append(handle)

    def flush(self, timeout_s: float) -> None:
        if self.report_on_flush:
            self.report(len(self.queue))

    def shutdown(self, timeout_s: float) -> None:
        if self.hang_shutdown:
            import time

            time.sleep(self.hang_shutdown)
        elif self.report_on_flush:
            self.report(len(self.queue))

    def abandon(self) -> None:
        return None

    def report(self, k: int, ok: bool = True) -> None:
        take, self.queue = self.queue[:k], self.queue[k:]
        self.sink(len(take), ok)

    def swallow(self, k: int) -> None:
        del self.queue[:k]  # the SDK lost them: nobody will ever report these


def make(**kwargs: Any) -> tuple[GuardedTelemetry, Scripted, Clock]:
    clock, backend = Clock(), Scripted()
    kwargs.setdefault("queue_size", 100_000)
    kwargs.setdefault("reconcile_after_s", 30.0)
    return GuardedTelemetry(backend, clock=clock, **kwargs), backend, clock


def emit(tel: GuardedTelemetry, n: int) -> None:
    for _ in range(n):
        with tel.span("rag.query", request_id="abcd1234"):
            pass


def identity(stats: dict[str, Any]) -> tuple[int, int]:
    total = stats["spans_exported"] + stats["export_failures"] + stats["spans_dropped"] + stats["pending"]
    return stats["spans_started"], total


def show(stats: dict[str, Any]) -> dict[str, int]:
    return {k: stats[k] for k in ("spans_started", "spans_exported", "export_failures", "spans_dropped", "pending")}


# ------------------------------------------------------------------ R2-2: a late report does not double count


def test_a_late_report_after_a_reclaim_moves_spans_from_dropped_to_exported_and_does_not_shrink_pending() -> None:
    tel, backend, clock = make(queue_size=100, reconcile_after_s=10.0)
    emit(tel, 100)
    clock.now += 11
    assert show(tel.stats()) == {
        "spans_started": 100, "spans_exported": 0, "export_failures": 0, "spans_dropped": 100, "pending": 0,
    }  # fmt: skip
    emit(tel, 60)  # admitted after the reclaim: really waiting
    backend.report(100)  # the slow exporter finally reports the first 100
    after = show(tel.stats())
    assert after == {
        "spans_started": 160, "spans_exported": 100, "export_failures": 0, "spans_dropped": 0, "pending": 60,
    }, after  # fmt: skip
    backend.report(60)
    assert show(tel.stats()) == {
        "spans_started": 160, "spans_exported": 160, "export_failures": 0, "spans_dropped": 0, "pending": 0,
    }  # fmt: skip


def test_late_failed_reports_are_counted_as_failures_not_as_drops() -> None:
    tel, backend, clock = make(reconcile_after_s=10.0)
    emit(tel, 20)
    clock.now += 11
    tel.stats()
    backend.report(20, ok=False)
    stats = tel.stats()
    assert (stats["export_failures"], stats["spans_dropped"], stats["spans_exported"]) == (20, 0, 0)


def test_a_report_for_more_spans_than_exist_is_ignored_and_the_identity_still_holds() -> None:
    tel, backend, _ = make()
    emit(tel, 5)
    tel.released(50, True)  # a buggy or duplicated report
    started, total = identity(tel.stats())
    assert started == total and tel.stats()["pending"] == 0


def test_open_spans_are_never_written_off_or_reported() -> None:
    tel, backend, clock = make(reconcile_after_s=10.0)
    with tel.span("rag.query"):
        emit(tel, 3)
        clock.now += 600
        stats = tel.stats()
        assert stats["pending"] == 1 + 0 and stats["spans_dropped"] == 3
        tel.released(10, True)  # nothing but the open span is left to report: ignored
        assert tel.stats()["pending"] == 1


def test_written_off_credit_expires_so_a_much_later_report_is_not_misread_as_a_late_one() -> None:
    tel, backend, clock = make(reconcile_after_s=10.0)
    emit(tel, 10)
    clock.now += 11
    tel.stats()  # 10 written off
    clock.now += 4 * 10.0 + 1  # nobody reported them for a long time: they are lost for good
    emit(tel, 10)
    backend.swallow(10)  # the old ones, as the SDK dropped them
    backend.report(10)  # the new ones
    stats = show(tel.stats())
    assert (stats["spans_exported"], stats["spans_dropped"], stats["pending"]) == (10, 10, 0), stats


@pytest.mark.parametrize("seed", range(25))
def test_the_identity_holds_after_every_step_of_a_random_history(seed: int) -> None:
    rng = random.Random(seed)
    tel, backend, clock = make(reconcile_after_s=10.0)
    for step in range(120):
        action = rng.choice(["emit", "emit", "report", "report_fail", "swallow", "tick", "flush", "stats", "over"])
        if action == "emit":
            emit(tel, rng.randint(1, 8))
        elif action == "report":
            backend.report(rng.randint(0, 10))
        elif action == "report_fail":
            backend.report(rng.randint(0, 5), ok=False)
        elif action == "swallow":
            backend.swallow(rng.randint(0, 6))
        elif action == "tick":
            clock.now += rng.choice([1.0, 5.0, 11.0, 45.0])
        elif action == "flush":
            tel.flush()
        elif action == "over":
            tel.released(rng.randint(1, 12), rng.random() < 0.8)  # duplicated or invented reports
        stats = tel.stats()
        started, total = identity(stats)
        assert started == total, f"seed {seed} step {step} after {action}: {show(stats)}"
        assert min(stats[k] for k in ("spans_exported", "export_failures", "spans_dropped", "pending")) >= 0


def test_the_identity_holds_under_queue_overflow_before_and_after_flush() -> None:
    tel, backend, _ = make(queue_size=10)
    emit(tel, 25)  # nothing is reported, so 15 are refused at admission
    stats = tel.stats()
    assert (stats["spans_started"], stats["spans_dropped"], stats["pending"]) == (25, 15, 10), show(stats)
    started, total = identity(stats)
    assert started == total
    tel.flush()  # the 10 waiting spans were swallowed by the backend: written off as dropped
    stats = tel.stats()
    started, total = identity(stats)
    assert started == total == 25 and stats["spans_dropped"] == 25 and stats["pending"] == 0, show(stats)


def test_a_backend_that_fails_to_start_or_end_a_span_leaves_the_identity_intact() -> None:
    tel, backend, _ = make()

    def broken_end(handle: int) -> None:
        raise RuntimeError("end failed")

    backend.end = broken_end  # type: ignore[method-assign]
    emit(tel, 3)
    started, total = identity(tel.stats())
    assert started == total == 3 and tel.stats()["spans_dropped"] == 3 and tel.stats()["errors"] == 3

    tel2, backend2, _ = make()

    def broken_start(*args: Any, **kwargs: Any) -> int:
        raise RuntimeError("start failed")

    backend2.start = broken_start  # type: ignore[method-assign]
    emit(tel2, 2)
    started2, total2 = identity(tel2.stats())
    assert started2 == total2 == 2 and tel2.stats()["spans_dropped"] == 2


# ------------------------------------------------------------------ R2-3: flush keeps the identity


def test_flush_counts_spans_the_backend_swallowed_as_dropped_instead_of_forgetting_them() -> None:
    tel, backend, _ = make()
    emit(tel, 90)
    backend.swallow(90)  # raising mask_otel_spans: nothing is ever reported
    tel.flush()
    stats = show(tel.stats())
    assert stats == {"spans_started": 90, "spans_exported": 0, "export_failures": 0, "spans_dropped": 90, "pending": 0}


def test_flush_after_everything_was_reported_drops_nothing() -> None:
    tel, backend, _ = make()
    emit(tel, 30)
    backend.report(30)
    tel.flush()
    stats = show(tel.stats())
    assert stats["spans_exported"] == 30 and stats["spans_dropped"] == 0 and stats["pending"] == 0


def test_spans_still_open_during_a_flush_stay_pending() -> None:
    tel, backend, _ = make()
    with tel.span("rag.query"):
        emit(tel, 2)
        backend.report(2)
        tel.flush()
        stats = tel.stats()
        assert stats["pending"] == 1 and stats["spans_dropped"] == 0 and stats["spans_exported"] == 2


# ------------------------------------------------------------------ R2-5: what is abandoned at exit is counted


def test_spans_abandoned_at_shutdown_are_counted_as_dropped_in_the_summary_line() -> None:
    tel, backend, _ = make(flush_timeout_s=0.2)
    backend.hang_shutdown = 2.0  # a slow server: the bounded shutdown gives up
    emit(tel, 40)
    backend.report(10)  # 10 got out, 30 are still waiting
    with structlog.testing.capture_logs() as logs:
        tel.shutdown()
    (summary,) = [e for e in logs if e["event"] == "observability_summary"]
    assert summary["spans_exported"] == 10 and summary["spans_dropped"] == 30 and summary["pending"] == 0, summary
    assert summary["flush_timeouts"] == 1
    started, total = identity(tel.stats())
    assert started == total


def test_a_healthy_shutdown_drops_nothing() -> None:
    tel, backend, _ = make()
    backend.report_on_flush = True
    emit(tel, 25)
    with structlog.testing.capture_logs() as logs:
        tel.shutdown()
    (summary,) = [e for e in logs if e["event"] == "observability_summary"]
    assert summary["spans_exported"] == 25 and summary["spans_dropped"] == 0 and summary["pending"] == 0


def test_a_late_report_after_the_abandon_moves_the_spans_to_export_failures_like_the_real_exporter_does() -> None:
    tel, backend, _ = make(flush_timeout_s=0.2)
    backend.hang_shutdown = 1.0
    emit(tel, 12)
    tel.shutdown()
    assert tel.stats()["spans_dropped"] == 12
    backend.report(12, ok=False)  # the abandoned exporter fails what is left, at once
    stats = tel.stats()
    assert (stats["export_failures"], stats["spans_dropped"]) == (12, 0)
    started, total = identity(stats)
    assert started == total
