"""M1.2: runtime (rows X5, X8, F9). No network; injected sleep and clock."""

from __future__ import annotations

import asyncio
import random

import httpx
import pytest
import structlog.testing
from langchain_core.messages import AIMessage

from agentic_rag.errors import BudgetExceeded, RagError
from agentic_rag.runtime import (
    Deadline,
    Gates,
    PolicyOutcome,
    RunContext,
    UsageTracker,
    error_info,
    guarded_call,
    is_transient,
    run_with_policy,
)
from tests.fakes import FakeClock


class StatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"status {status_code}")
        self.status_code = status_code


class FakeRateLimitError(Exception):
    pass


class FakeAPIConnectionError(Exception):
    pass


class FakeAPITimeoutError(Exception):
    pass


# ---------------------------------------------------------------- usage tracker


def test_usage_reported_by_server_is_used() -> None:
    tracker = UsageTracker(max_tokens=1000)
    msg = AIMessage(content="hello", usage_metadata={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18})
    tracker.record("synthesizer", msg, est_tokens=999)
    usage = tracker.snapshot()
    assert (usage.input_tokens, usage.output_tokens, usage.llm_calls) == (11, 7, 1)


def test_usage_estimated_when_server_reports_none() -> None:
    tracker = UsageTracker(max_tokens=1000)
    tracker.record("synthesizer", AIMessage(content="x" * 40), est_tokens=25)
    usage = tracker.snapshot()
    assert usage.input_tokens == 25
    assert usage.output_tokens == 10  # chars / 4
    assert usage.llm_calls == 1


def test_embedding_result_counts_a_call_and_input_tokens_only() -> None:
    tracker = UsageTracker(max_tokens=1000)
    tracker.record("embed", [[0.1, 0.2]], est_tokens=5)
    usage = tracker.snapshot()
    assert (usage.input_tokens, usage.output_tokens, usage.llm_calls) == (5, 0, 1)


async def test_usage_sums_under_concurrency() -> None:
    tracker = UsageTracker(max_tokens=10_000_000)

    async def one(i: int) -> None:
        await asyncio.sleep(0)
        tracker.record("embed", [[0.0]], est_tokens=3)

    await asyncio.gather(*(one(i) for i in range(200)))
    usage = tracker.snapshot()
    assert usage.llm_calls == 200 and usage.input_tokens == 600


def test_budget_exceeded_raises_before_next_call() -> None:
    tracker = UsageTracker(max_tokens=10)
    tracker.check_budget()
    tracker.record("embed", [[0.0]], est_tokens=10)
    with pytest.raises(BudgetExceeded) as info:
        tracker.check_budget()
    assert info.value.code == "BUDGET_EXCEEDED"


def test_the_maximum_is_inclusive_after_a_call_and_spent_before_the_next_one() -> None:
    """Used == max: no budget left to start another call, but the call that reached it did not overrun."""
    tracker = UsageTracker(max_tokens=10)
    tracker.record("synthesizer", [[0.0]], est_tokens=10)
    assert tracker.total_tokens() == 10
    tracker.check_overrun()  # exactly the maximum is not an overrun
    with pytest.raises(BudgetExceeded):
        tracker.check_budget()  # but nothing is left for another call
    tracker.record("synthesizer", [[0.0]], est_tokens=1)
    with pytest.raises(BudgetExceeded) as info:
        tracker.check_overrun()  # 11 > 10
    assert info.value.code == "BUDGET_EXCEEDED"
    assert info.value.details == {"max_tokens_per_request": 10, "used": 11}


async def test_guarded_call_checks_budget_before_calling() -> None:
    tracker = UsageTracker(max_tokens=1)
    tracker.record("embed", [[0.0]], est_tokens=5)
    called = False

    async def fn() -> list[list[float]]:
        nonlocal called
        called = True
        return [[0.0]]

    with pytest.raises(BudgetExceeded):
        await guarded_call(tracker, None, "embed", fn, timeout_s=1, est_tokens=1)
    assert not called


async def test_guarded_call_records_usage_and_returns_result() -> None:
    tracker = UsageTracker(max_tokens=100)

    async def fn() -> AIMessage:
        return AIMessage(content="abcd")

    result = await guarded_call(tracker, None, "synthesizer", fn, timeout_s=1, est_tokens=8)
    assert result.content == "abcd"
    assert tracker.snapshot().llm_calls == 1


async def test_guarded_call_timeout_raises_timeout_error_and_records_nothing() -> None:
    tracker = UsageTracker(max_tokens=100)

    async def slow() -> list[list[float]]:
        await asyncio.sleep(5)
        return [[0.0]]

    with pytest.raises(TimeoutError):
        await guarded_call(tracker, None, "embed", slow, timeout_s=0.01)
    assert tracker.snapshot().llm_calls == 0


async def test_guarded_call_gate_wait_is_outside_the_step_timeout() -> None:
    tracker = UsageTracker(max_tokens=100)
    gates = Gates(llm=asyncio.Semaphore(1))
    await gates.llm.acquire()

    async def fn() -> list[list[float]]:
        return [[0.0]]

    task = asyncio.create_task(guarded_call(tracker, gates, "embed", fn, timeout_s=0.05))
    await asyncio.sleep(0.15)  # longer than the timeout: the permit wait must not count
    assert not task.done()
    gates.llm.release()
    assert await task == [[0.0]]


# ---------------------------------------------------------------- deadlines


def test_deadline_soft_and_hard_with_fake_clock() -> None:
    clock = FakeClock(100.0)
    deadline = Deadline(soft_s=240, hard_s=420, clock=clock)
    assert not deadline.soft_passed()
    assert deadline.hard_remaining() == 420
    clock.advance(240)
    assert deadline.soft_passed()
    assert deadline.hard_remaining() == 180
    clock.advance(500)
    assert deadline.hard_remaining() == 0  # never negative
    assert deadline.elapsed() == 740


def test_run_context_holds_progress_list_per_query() -> None:
    ctx_a = RunContext(request_id="a", tracker=UsageTracker(10), deadline=Deadline(1, 2, FakeClock()))
    ctx_b = RunContext(request_id="b", tracker=UsageTracker(10), deadline=Deadline(1, 2, FakeClock()))
    ctx_a.progress.append(object())  # type: ignore[arg-type]
    assert ctx_b.progress == []


# ---------------------------------------------------------------- transient classification


@pytest.mark.parametrize("status", [408, 409, 429, 500, 502, 503, 504])
def test_transient_status_codes(status: int) -> None:
    assert is_transient(StatusError(status))


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_non_transient_status_codes(status: int) -> None:
    assert not is_transient(StatusError(status))


def test_no_retry_on_model_not_found() -> None:
    assert not is_transient(StatusError(404))


def test_connection_refused_is_transient() -> None:
    assert is_transient(httpx.ConnectError("refused"))
    assert is_transient(ConnectionRefusedError())
    assert is_transient(TimeoutError())


def test_named_client_errors_are_transient_and_programming_errors_are_not() -> None:
    assert is_transient(FakeRateLimitError())
    assert is_transient(FakeAPIConnectionError())
    assert is_transient(FakeAPITimeoutError())
    assert not is_transient(ValueError("bug"))
    assert not is_transient(KeyError("bug"))


def test_error_info_never_carries_message_text_of_unknown_errors() -> None:
    info = error_info(ValueError("secret document text"))
    assert info.code == "INTERNAL"
    assert "secret document text" not in info.message
    assert error_info(TimeoutError()).code == "UPSTREAM_MODEL_ERROR"
    assert error_info(RagError("PATH_NOT_ALLOWED", "no")).code == "PATH_NOT_ALLOWED"


# ---------------------------------------------------------------- run_with_policy


class Sleeper:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


def policy(sleeper: Sleeper, **kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "max_attempts": 4,
        "initial_backoff_s": 0.5,
        "max_backoff_s": 1.5,
        "jitter": False,
        "is_transient": is_transient,
        "sleep": sleeper,
    }
    base.update(kw)
    return base


async def test_retry_then_success_with_exponential_backoff() -> None:
    sleeper, calls = Sleeper(), 0

    async def fn() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise StatusError(503)
        return "done"

    outcome = await run_with_policy(fn, **policy(sleeper))  # type: ignore[arg-type]
    assert isinstance(outcome, PolicyOutcome)
    assert (outcome.status, outcome.value, outcome.attempts) == ("ok", "done", 3)
    assert sleeper.delays == [0.5, 1.0]


async def test_a_retry_log_carries_the_request_id_it_is_given_and_none_otherwise() -> None:
    async def fn() -> str:
        raise StatusError(503)

    with structlog.testing.capture_logs() as logs:
        await run_with_policy(fn, **policy(Sleeper(), max_attempts=2), request_id="abc123")  # type: ignore[arg-type]
        await run_with_policy(fn, **policy(Sleeper(), max_attempts=2))  # type: ignore[arg-type]
    first, second = [entry for entry in logs if entry["event"] == "retry_scheduled"]
    assert first["request_id"] == "abc123" and "request_id" not in second


async def test_backoff_is_capped() -> None:
    sleeper = Sleeper()

    async def fn() -> str:
        raise StatusError(429)

    outcome = await run_with_policy(fn, **policy(sleeper, max_attempts=5))  # type: ignore[arg-type]
    assert outcome.status == "failed" and outcome.attempts == 5
    assert sleeper.delays == [0.5, 1.0, 1.5, 1.5]


async def test_full_jitter_stays_below_the_cap() -> None:
    sleeper = Sleeper()

    async def fn() -> str:
        raise StatusError(503)

    await run_with_policy(fn, **policy(sleeper, jitter=True, rng=random.Random(1)))  # type: ignore[arg-type]
    assert len(sleeper.delays) == 3
    assert all(0 <= d <= cap for d, cap in zip(sleeper.delays, [0.5, 1.0, 1.5], strict=True))


async def test_non_transient_error_fails_at_once() -> None:
    sleeper, calls = Sleeper(), 0

    async def fn() -> str:
        nonlocal calls
        calls += 1
        raise StatusError(401)

    outcome = await run_with_policy(fn, **policy(sleeper))  # type: ignore[arg-type]
    assert (outcome.status, outcome.attempts, calls) == ("failed", 1, 1)
    assert sleeper.delays == []
    assert outcome.error is not None


async def test_timeouts_exhaust_into_timeout_status() -> None:
    sleeper = Sleeper()

    async def fn() -> str:
        raise TimeoutError

    outcome = await run_with_policy(fn, **policy(sleeper, max_attempts=2))  # type: ignore[arg-type]
    assert (outcome.status, outcome.attempts) == ("timeout", 2)


async def test_budget_exceeded_passes_through_run_with_policy() -> None:
    async def fn() -> str:
        raise BudgetExceeded()

    with pytest.raises(BudgetExceeded):
        await run_with_policy(fn, **policy(Sleeper()))  # type: ignore[arg-type]


async def test_cancellation_during_backoff_stops_retrying() -> None:
    calls = 0

    async def fn() -> str:
        nonlocal calls
        calls += 1
        raise StatusError(503)

    task = asyncio.create_task(
        run_with_policy(fn, **policy(asyncio.sleep, initial_backoff_s=60, max_backoff_s=60))  # type: ignore[arg-type]
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == 1


async def test_e2e_server_busy_retry_then_success() -> None:
    """A 429 then a 503 then success, through guarded_call under the policy (row F9)."""
    sleeper, statuses = Sleeper(), [429, 503]
    tracker = UsageTracker(max_tokens=1000)

    async def attempt() -> list[list[float]]:
        async def call() -> list[list[float]]:
            if statuses:
                raise StatusError(statuses.pop(0))
            return [[1.0]]

        return await guarded_call(tracker, None, "embed", call, timeout_s=1, est_tokens=2)

    outcome = await run_with_policy(attempt, **policy(sleeper))  # type: ignore[arg-type]
    assert outcome.status == "ok" and outcome.attempts == 3
    assert tracker.snapshot().llm_calls == 1  # only the successful call is recorded
