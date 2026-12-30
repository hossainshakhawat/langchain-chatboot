"""O2/O3: the telemetry facade: no-op, redaction at one choke point, failure isolation. A fake backend, no SDK."""

from __future__ import annotations

import asyncio
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
import structlog

from agentic_rag.errors import BudgetExceeded, RagError
from agentic_rag.observability import (
    METADATA_FIELDS,
    NOOP,
    GuardedTelemetry,
    NoopTelemetry,
    current_telemetry,
    use_telemetry,
)

CANARY = "CANARYtext-ZZZ-9q"  # not hex, has capitals: cannot pass any per-key shape rule


class FakeBackend:
    def __init__(self) -> None:
        self.starts: list[dict[str, Any]] = []
        self.updates: list[dict[str, Any]] = []
        self.ends: list[Any] = []
        self.flushes: list[float] = []
        self.shutdowns: list[float] = []
        self.sink: Any = None
        self.fail: set[str] = set()
        self.flush_seconds = 0.0

    def bind(self, sink: Any) -> None:
        self.sink = sink

    def start(self, name: str, kind: str, parent: Any, attrs: dict[str, Any]) -> Any:
        if "start" in self.fail:
            raise RuntimeError(f"backend down {CANARY}")
        handle = {"id": len(self.starts), "name": name}
        self.starts.append({"handle": handle, "name": name, "kind": kind, "parent": parent, "attrs": dict(attrs)})
        return handle

    def update(self, handle: Any, attrs: dict[str, Any], *, input: Any = None, output: Any = None, error: bool = False) -> None:  # noqa: A002
        if "update" in self.fail:
            raise RuntimeError("update failed")
        self.updates.append({"handle": handle, "attrs": dict(attrs), "input": input, "output": output, "error": error})

    def end(self, handle: Any) -> None:
        if "end" in self.fail:
            raise RuntimeError("end failed")
        self.ends.append(handle)

    def flush(self, timeout_s: float) -> None:
        if "flush" in self.fail:
            raise RuntimeError("flush failed")
        time.sleep(self.flush_seconds)
        self.flushes.append(timeout_s)

    def shutdown(self, timeout_s: float) -> None:
        time.sleep(self.flush_seconds)
        self.shutdowns.append(timeout_s)

    def everything(self) -> str:
        return repr((self.starts, self.updates, self.ends))


def make(backend: FakeBackend | None = None, **kwargs: Any) -> tuple[GuardedTelemetry, FakeBackend]:
    backend = backend or FakeBackend()
    return GuardedTelemetry(backend, **kwargs), backend


# ------------------------------------------------------------------ no-op


def test_noop_is_the_default_and_does_nothing_even_when_called_with_anything() -> None:
    assert isinstance(current_telemetry(), NoopTelemetry) and current_telemetry() is NOOP
    calls: list[str] = []
    with NOOP.span("rag.query", kind="span", request_id="abc123", whatever=object()) as span:
        span.set(status="answered", anything=CANARY)
        span.content(input=lambda: calls.append("input evaluated") or "x", output="y")
    assert calls == [], "a content callable must never run when nothing is captured"
    assert NOOP.enabled is False and NOOP.stats()["enabled"] is False
    NOOP.flush()
    NOOP.shutdown()


def test_noop_span_propagates_the_body_exception_untouched() -> None:
    error = ValueError("x")
    with pytest.raises(ValueError) as info, NOOP.span("n"):
        raise error
    assert info.value is error


def test_use_telemetry_scopes_the_current_instance_and_restores_it() -> None:
    tel, _ = make()
    with use_telemetry(tel):
        assert current_telemetry() is tel
    assert current_telemetry() is NOOP


async def test_the_current_instance_reaches_tasks_created_inside_the_scope() -> None:
    tel, backend = make()

    async def worker() -> None:
        with current_telemetry().span("worker"):
            pass

    with use_telemetry(tel):
        await asyncio.gather(worker(), worker())
    assert [s["name"] for s in backend.starts] == ["worker", "worker"]


# ------------------------------------------------------------------ structure


def test_spans_nest_and_close_in_order_with_explicit_parents() -> None:
    tel, backend = make()
    with tel.span("rag.query", request_id="a1b2c3") as root:
        with tel.span("dispatcher", kind="generation", role="dispatcher"):
            pass
        with tel.span("retrieval_agent", kind="retriever", task_id="r0-0") as agent:
            agent.set(status="ok", hits=3, top_score=0.91)
        root.set(status="answered", answer_mode="llm")
    names = [s["name"] for s in backend.starts]
    assert names == ["rag.query", "dispatcher", "retrieval_agent"]
    root_handle = backend.starts[0]["handle"]
    assert backend.starts[0]["parent"] is None
    assert backend.starts[1]["parent"] is root_handle and backend.starts[2]["parent"] is root_handle
    assert [s["kind"] for s in backend.starts] == ["span", "generation", "retriever"]
    assert len(backend.ends) == 3 and backend.ends[-1] is root_handle  # the root ends last
    assert tel.stats()["spans_started"] == 3


def test_an_exception_in_the_body_is_recorded_by_code_only_and_re_raised_unchanged() -> None:
    tel, backend = make()
    for exc, expected in (
        (BudgetExceeded({"used": 5}), "BUDGET_EXCEEDED"),
        (RagError("UPSTREAM_MODEL_ERROR", f"secret {CANARY}"), "UPSTREAM_MODEL_ERROR"),
        (TimeoutError(CANARY), "TIMEOUT"),
        (KeyError(CANARY), "KeyError"),
    ):
        with pytest.raises(type(exc)) as info, tel.span("node"):
            raise exc
        assert info.value is exc
        last = backend.updates[-1]
        assert last["error"] is True
        assert last["attrs"].get("error_code") == expected or last["attrs"].get("error_type") == expected
    assert CANARY not in backend.everything(), "exception messages must never reach the backend"


async def test_cancellation_is_recorded_and_propagates() -> None:
    tel, backend = make()

    async def body() -> None:
        with tel.span("node"):
            await asyncio.sleep(10)

    task = asyncio.create_task(body())
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert backend.updates[-1]["attrs"]["error_code"] == "CANCELLED" and len(backend.ends) == 1


# ------------------------------------------------------------------ redaction: one choke point


def test_unknown_keys_are_dropped_and_counted_known_keys_pass() -> None:
    tel, backend = make()
    with tel.span("n", request_id="a1b2c3", question=CANARY, document_text=CANARY, prompt=CANARY) as span:
        span.set(status="answered", latency_ms=12.5, output=CANARY, hits=3, degraded=True)
    sent = backend.starts[0]["attrs"] | backend.updates[0]["attrs"]
    assert sent == {"request_id": "a1b2c3", "status": "answered", "latency_ms": 12.5, "hits": 3, "degraded": True}
    assert tel.stats()["redacted_fields"] == 4
    assert CANARY not in backend.everything()


def test_values_must_have_the_shape_of_their_field_text_cannot_ride_in_an_allowed_key() -> None:
    tel, backend = make()
    hostile = {
        "request_id": f"{CANARY}", "status": f"answered {CANARY}", "node": "a b", "role": CANARY,
        "error_code": f"E {CANARY}", "model": f"{CANARY} with spaces", "task_id": "x" * 200, "answer_mode": "LLM",
        "hits": CANARY, "latency_ms": float("nan"), "attempts": float("inf"), "degraded": "yes", "rounds": [1],
    }  # fmt: skip
    with tel.span("n") as span:
        span.set(**hostile)
    sent = backend.updates[0]["attrs"] if backend.updates else {}
    assert sent == {}, sent
    assert tel.stats()["redacted_fields"] == len(hostile)
    assert CANARY not in backend.everything()


def test_names_are_checked_too_a_span_name_is_not_a_content_channel() -> None:
    tel, backend = make()
    with tel.span(f"query {CANARY}"):
        pass
    assert backend.starts[0]["name"] == "span" and CANARY not in backend.everything()


def test_the_canary_in_a_question_a_document_and_a_model_output_never_reaches_the_backend() -> None:
    tel, backend = make(capture_content=False)
    question, document, answer = f"what is {CANARY}?", f"... {CANARY} ...", f"it is {CANARY}"
    with tel.span("rag.query", request_id="a1b2c3") as root:
        root.content(input=question, output=lambda: answer)
        with tel.span("retrieval_agent", kind="retriever") as agent:
            agent.content(input=question, output=[document])
            agent.set(hits=1)
        with tel.span("synthesizer", kind="generation", role="synthesizer", model="llama3.1:8b") as gen:
            gen.content(input={"sources": document, "question": question}, output=answer)
            gen.set(input_tokens=10, output_tokens=5)
    blob = backend.everything()
    assert CANARY not in blob
    assert all(u["input"] is None and u["output"] is None for u in backend.updates)
    assert tel.stats()["capture_content"] is False


def test_capture_content_true_passes_content_truncated_and_evaluates_callables_lazily() -> None:
    tel, backend = make(capture_content=True, max_content_chars=20)
    calls: list[int] = []
    with tel.span("rag.query") as root:
        root.content(input="x" * 100, output=lambda: calls.append(1) or {"answer": "y" * 100})
    update = backend.updates[0]
    assert update["input"] == "x" * 20 + "…" and calls == [1]
    assert update["output"].startswith('{"answer": "yyy') and update["output"].endswith("…") and len(update["output"]) == 21
    # metadata keys are still allow-listed with content capture on
    with tel.span("n", question="nope") as span:
        span.set(prompt="nope")
    assert "question" not in backend.starts[-1]["attrs"]


def test_capture_content_never_widens_the_metadata_allow_list_and_survives_unserialisable_values() -> None:
    tel, backend = make(capture_content=True)
    with tel.span("n") as span:
        span.content(input=object(), output=lambda: 1 / 0)  # a failing callable must not break the request
    assert tel.stats()["errors"] >= 1


def test_metadata_fields_documented_for_the_readme_are_the_single_source_of_truth() -> None:
    assert {"request_id", "status", "latency_ms", "input_tokens", "output_tokens", "error_code", "hits", "top_score"} <= set(METADATA_FIELDS)
    assert not {"question", "answer", "prompt", "text", "path", "source", "sub_question", "snippet"} & set(METADATA_FIELDS)


# ------------------------------------------------------------------ failure isolation


def test_a_backend_that_raises_never_fails_or_changes_the_request() -> None:
    for broken in ({"start"}, {"update"}, {"end"}, {"start", "update", "end"}):
        backend = FakeBackend()
        backend.fail = set(broken)
        tel, _ = make(backend)
        with tel.span("rag.query", request_id="a1b2c3") as root:
            with tel.span("child") as child:
                child.set(status="ok")
            root.set(status="answered")
            result = 42
        assert result == 42
        assert tel.stats()["errors"] >= 1, broken
        assert CANARY not in str(tel.stats())  # the backend's exception text is never kept


def test_a_failing_backend_does_not_swallow_the_bodys_own_exception() -> None:
    backend = FakeBackend()
    backend.fail = {"start", "update", "end"}
    tel, _ = make(backend)
    with pytest.raises(ZeroDivisionError), tel.span("n"):
        1 / 0  # noqa: B018


def test_queue_full_drops_new_spans_counts_them_and_keeps_running_the_body() -> None:
    tel, backend = make(queue_size=10)
    ran = 0
    for _ in range(25):  # nothing is ever exported, so the in-flight count only grows
        with tel.span("n") as span:
            span.set(status="ok")
            ran += 1
    assert ran == 25
    stats = tel.stats()
    assert len(backend.starts) == 10 and stats["spans_dropped"] == 15 and stats["pending"] == 10
    # an export frees capacity
    tel.released(4, True)
    with tel.span("again"):
        pass
    assert len(backend.starts) == 11 and tel.stats()["spans_exported"] == 4


def test_a_dropped_parent_makes_its_whole_subtree_a_no_op_not_orphans() -> None:
    tel, backend = make(queue_size=10)
    for _ in range(10):
        with tel.span("fill"):
            pass
    with tel.span("root") as root, tel.span("child") as child:
        root.set(status="ok")
        child.set(status="ok")
    assert [s["name"] for s in backend.starts] == ["fill"] * 10
    assert tel.stats()["spans_dropped"] >= 1


def test_a_failed_export_is_counted_and_warned_about_exactly_once() -> None:
    tel, _ = make()
    with structlog.testing.capture_logs() as logs:
        tel.released(3, False)
        tel.released(2, False)
        tel.released(1, True)
    warnings = [e for e in logs if e["event"] == "langfuse_export_failed"]
    assert len(warnings) == 1 and warnings[0]["log_level"] == "warning"
    stats = tel.stats()
    assert stats["export_failures"] == 5 and stats["spans_exported"] == 1


def test_flush_and_shutdown_are_bounded_even_when_the_backend_hangs() -> None:
    backend = FakeBackend()
    backend.flush_seconds = 5.0
    tel, _ = make(backend, flush_timeout_s=0.2)
    started = time.monotonic()
    tel.flush()
    tel.shutdown()
    assert time.monotonic() - started < 1.5
    assert tel.stats()["flush_timeouts"] == 2


def test_flush_and_shutdown_swallow_backend_errors_and_shutdown_is_idempotent() -> None:
    backend = FakeBackend()
    backend.fail = {"flush"}
    tel, _ = make(backend)
    tel.flush()
    tel.shutdown()
    tel.shutdown()
    assert len(backend.shutdowns) == 1
    assert tel.stats()["errors"] >= 1
    with tel.span("after shutdown") as span:  # a no-op now, never an error
        span.set(status="ok")
    assert backend.starts == []


def test_a_successful_flush_clears_the_in_flight_count_so_the_queue_cannot_leak_shut() -> None:
    tel, backend = make(queue_size=10)
    for _ in range(10):
        with tel.span("n"):
            pass
    assert tel.stats()["pending"] == 10
    tel.flush()
    assert tel.stats()["pending"] == 0 and backend.flushes


def test_counters_are_exact_under_concurrent_threads() -> None:
    tel, backend = make(queue_size=2048)

    def work(_: int) -> None:
        for _ in range(50):
            with tel.span("n") as span:
                span.set(status="ok", bogus=1)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(8)))
    stats = tel.stats()
    assert stats["spans_started"] == 400 and stats["redacted_fields"] == 400 and len(backend.starts) == 400


# ------------------------------------------------------------------ sampling


def test_sampling_is_decided_once_per_trace_at_the_root() -> None:
    tel, backend = make(sample_rate=0.0)
    with tel.span("rag.query") as root, tel.span("child"):
        root.set(status="ok")
    assert backend.starts == [] and tel.stats()["traces_sampled_out"] == 1

    tel, backend = make(sample_rate=0.5, rng=random.Random(7))
    kept = 0
    for _ in range(200):
        before = len(backend.starts)
        with tel.span("rag.query"), tel.span("child"):
            pass
        added = len(backend.starts) - before
        assert added in (0, 2)  # a trace is whole or absent
        kept += added // 2
    assert 60 < kept < 140

    tel, backend = make(sample_rate=1.0)
    with tel.span("a"):
        pass
    assert len(backend.starts) == 1


def test_stats_shape_is_stable_and_has_no_text() -> None:
    tel, _ = make()
    stats = tel.stats()
    assert set(stats) == {
        "enabled", "capture_content", "spans_started", "spans_exported", "export_failures", "spans_dropped",
        "traces_sampled_out", "redacted_fields", "errors", "flush_timeouts", "pending",
    }  # fmt: skip
    assert all(isinstance(v, bool | int) for v in stats.values())
    assert threading.active_count() >= 1
