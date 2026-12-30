"""M2: the in-flight counter must not leak. Three ways a span used to vanish inside the SDK or OpenTelemetry without the
exporter ever reporting it (so ``pending`` stayed at ``queue_size`` and monitoring went silently dead):

* ``LANGFUSE_TRACING_ENABLED=false`` in the environment, and ``LANGFUSE_DEBUG=true`` (the SDK reads both itself);
* ``OTEL_TRACES_SAMPLER=always_off`` / ``OTEL_SDK_DISABLED=true`` (``TracerProvider()`` reads ``OTEL_*``);
* a ``mask_otel_spans`` that raises (the SDK drops the batch without calling the exporter).

The first two are removed at the source (explicit sampler, variables forced while the client is built); the third,
and any other lost span, is reclaimed by a time-based reconcile and counted as a drop. Repro: ARCH_REVIEW_LF_R1 M2.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator
from typing import Any

import pytest

pytest.importorskip("langfuse")

from agentic_rag.observability import GuardedTelemetry  # noqa: E402
from agentic_rag.observability.factory import build_telemetry  # noqa: E402
from tests.fake_backend import FakeBackend  # noqa: E402
from tests.fake_langfuse import FakeLangfuse, fake_langfuse  # noqa: E402
from tests.fakes import make_config  # noqa: E402

KEYS = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test-0123456789", "LANGFUSE_SECRET_KEY": "sk-lf-test-fedcba9876"}  # pragma: allowlist secret


@pytest.fixture(autouse=True)
def fresh_sdk(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for var in (
        "LANGFUSE_HOST", "LANGFUSE_BASE_URL", "LANGFUSE_TRACING_ENABLED", "LANGFUSE_DEBUG", "OTEL_SDK_DISABLED",
        "OTEL_TRACES_SAMPLER", "OTEL_TRACES_SAMPLER_ARG",
    ):  # fmt: skip
        monkeypatch.delenv(var, raising=False)
    yield
    from langfuse._client.resource_manager import LangfuseResourceManager

    LangfuseResourceManager.reset()


def build(server: FakeLangfuse, **lf: Any) -> GuardedTelemetry:
    cfg = make_config(observability={"langfuse": {"enabled": True, "host": server.url, **lf}})
    tel = build_telemetry(cfg, KEYS)
    assert isinstance(tel, GuardedTelemetry)
    return tel


def emit(tel: GuardedTelemetry, traces: int) -> None:
    for _ in range(traces):
        with tel.span("rag.query", request_id="abcd1234") as root:
            root.set(status="answered")


def wait_for_pending_zero(tel: GuardedTelemetry, seconds: float = 6.0) -> dict[str, int | bool]:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if tel.stats()["pending"] == 0:
            break
        time.sleep(0.05)
    return tel.stats()


# ------------------------------------------------------------------ removed at the source


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("LANGFUSE_TRACING_ENABLED", "false"),
        ("OTEL_TRACES_SAMPLER", "always_off"),
        ("OTEL_TRACES_SAMPLER", "traceidratio"),
        ("OTEL_SDK_DISABLED", "true"),
    ],
)
def test_the_environment_cannot_switch_the_export_off_behind_the_counters(
    variable: str, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(variable, value)
    if variable == "OTEL_TRACES_SAMPLER":
        monkeypatch.setenv("OTEL_TRACES_SAMPLER_ARG", "0")
    with fake_langfuse() as server:
        tel = build(server, queue_size=50)
        emit(tel, 120)  # more spans than queue_size: a leak would show as dropped spans and no export
        stats = wait_for_pending_zero(tel)
        tel.shutdown()
        assert server.requests, f"{variable}={value} silently disabled the export"
        assert stats["pending"] == 0 and stats["spans_exported"] + stats["spans_dropped"] == 120, stats
        assert stats["spans_exported"] >= 50


def test_the_variables_are_forced_only_while_the_client_is_built_then_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in (("LANGFUSE_TRACING_ENABLED", "false"), ("LANGFUSE_DEBUG", "true"), ("OTEL_SDK_DISABLED", "true")):
        monkeypatch.setenv(name, value)
    with fake_langfuse() as server:
        tel = build(server)
        assert (os.environ["LANGFUSE_TRACING_ENABLED"], os.environ["LANGFUSE_DEBUG"], os.environ["OTEL_SDK_DISABLED"]) == (
            "false", "true", "true"
        ), "the operator's environment is left as it was (only read at construction, checked in the SDK source)"  # fmt: skip
        tel.shutdown()


def test_langfuse_debug_in_the_environment_does_not_turn_on_the_sdk_debug_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_DEBUG", "true")
    sdk_logger = logging.getLogger("langfuse")
    before = sdk_logger.level
    with fake_langfuse() as server:
        tel = build(server)
        level = sdk_logger.level
        tel.shutdown()
    assert level != logging.DEBUG or before == logging.DEBUG, "the SDK was put into debug mode by the environment"


# ------------------------------------------------------------------ reclaimed when something else swallows a span


def test_a_raising_export_filter_is_reclaimed_counted_as_drops_and_monitoring_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    import agentic_rag.observability.langfuse_backend as lb

    def boom(capture: bool) -> Any:
        def mask(*, params: Any) -> Any:
            raise RuntimeError("filter bug")

        return mask

    monkeypatch.setattr(lb, "export_filter", boom)
    with fake_langfuse() as server:
        tel = build(server, queue_size=10, export_timeout_s=0.2)  # reconcile bound: 3 x 0.2 + 1 s
        emit(tel, 25)
        time.sleep(0.5)
        stuck = tel.stats()
        assert stuck["pending"] == 10 and stuck["spans_dropped"] == 15 and server.requests == [], "the leak, as the architect saw it"
        time.sleep(2.2)  # past the bound with no exporter progress
        emit(tel, 1)  # admission reconciles first
        after = tel.stats()
        tel.shutdown()
    assert after["spans_dropped"] >= 15 + 10, "the lost spans are counted as drops"
    assert after["pending"] <= 1 and after["spans_started"] == 10 + 1, "monitoring accepts spans again"


def test_flush_after_a_raising_export_filter_counts_the_swallowed_spans_as_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """R2-3, real SDK: ``flush()`` used to set pending to the open count, so swallowed spans vanished uncounted."""
    import agentic_rag.observability.langfuse_backend as lb

    def boom(capture: bool) -> Any:
        def mask(*, params: Any) -> Any:
            raise RuntimeError("filter bug")

        return mask

    monkeypatch.setattr(lb, "export_filter", boom)
    with fake_langfuse() as server:
        tel = build(server, queue_size=500)
        emit(tel, 90)
        tel.flush()
        stats = tel.stats()
        tel.shutdown()
    assert (stats["spans_started"], stats["spans_exported"], stats["spans_dropped"], stats["pending"]) == (90, 0, 90, 0)
    assert server.requests == []


def test_a_slow_server_at_exit_leaves_the_identity_and_counts_the_abandoned_spans_as_dropped() -> None:
    """R2-5, real SDK: the spans abandoned when the bounded shutdown gives up are dropped, not 'pending'."""
    import structlog

    with fake_langfuse() as server:
        server.delay_s = 0.6
        tel = build(server, queue_size=600, flush_timeout_s=0.3, export_timeout_s=5)
        emit(tel, 400)
        with structlog.testing.capture_logs() as logs:
            tel.shutdown()
        (summary,) = [e for e in logs if e["event"] == "observability_summary"]
    assert summary["pending"] == 0 and summary["spans_dropped"] > 0, summary
    total = summary["spans_exported"] + summary["export_failures"] + summary["spans_dropped"] + summary["pending"]
    assert total == summary["spans_started"] == 400, summary


def test_a_healthy_slow_exporter_is_not_mistaken_for_a_leak() -> None:
    with fake_langfuse() as server:
        server.delay_s = 0.4
        tel = build(server, queue_size=200, export_timeout_s=2.0)
        emit(tel, 100)
        stats = wait_for_pending_zero(tel, seconds=10)
        tel.shutdown()
    assert stats["spans_dropped"] == 0 and stats["spans_exported"] == 100, stats


# ------------------------------------------------------------------ the reconcile itself (fake clock, fake backend)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make(**kwargs: Any) -> tuple[GuardedTelemetry, FakeBackend, Clock]:
    clock = Clock()
    backend = FakeBackend()
    return GuardedTelemetry(backend, clock=clock, **kwargs), backend, clock


def finish(tel: GuardedTelemetry, n: int) -> None:
    for _ in range(n):
        with tel.span("rag.query"):
            pass


def test_spans_that_are_never_reported_are_reclaimed_after_the_bound_and_counted_as_drops() -> None:
    tel, _, clock = make(queue_size=10, reconcile_after_s=30.0)
    finish(tel, 10)
    assert tel.stats()["pending"] == 10
    clock.now += 29.0
    assert tel.stats()["pending"] == 10, "not yet"
    clock.now += 2.0
    stats = tel.stats()
    assert stats["pending"] == 0 and stats["spans_dropped"] == 10
    finish(tel, 3)
    assert tel.stats()["spans_started"] == 13, "admission is open again"


def test_progress_by_the_exporter_resets_the_clock() -> None:
    tel, backend, clock = make(queue_size=10, reconcile_after_s=30.0)
    finish(tel, 6)
    clock.now += 25.0
    tel.released(2, True)  # the exporter is alive
    clock.now += 25.0
    assert tel.stats()["pending"] == 4 and tel.stats()["spans_dropped"] == 0
    clock.now += 6.0
    assert tel.stats()["pending"] == 0 and tel.stats()["spans_dropped"] == 4


def test_open_spans_are_never_reclaimed() -> None:
    tel, _, clock = make(queue_size=10, reconcile_after_s=30.0)
    with tel.span("rag.query"):
        clock.now += 600.0  # a long query
        stats = tel.stats()
        assert stats["pending"] == 1 and stats["spans_dropped"] == 0
        with tel.span("child"):
            pass
    assert tel.stats()["pending"] == 2


def test_the_loss_is_logged_once_without_any_text() -> None:
    import structlog

    tel, _, clock = make(queue_size=10, reconcile_after_s=30.0)
    with structlog.testing.capture_logs() as logs:
        finish(tel, 4)
        clock.now += 31.0
        tel.stats()
        finish(tel, 4)
        clock.now += 31.0
        tel.stats()
    lost = [e for e in logs if e["event"] == "langfuse_spans_lost"]
    assert len(lost) == 1 and lost[0]["log_level"] == "warning" and lost[0]["spans"] == 4


def test_the_default_bound_comes_from_the_export_timeout_in_the_config() -> None:
    from agentic_rag.observability.langfuse_backend import reconcile_after_s

    assert reconcile_after_s(3.0) == 3 * 3.0 + 1.0
    assert reconcile_after_s(30.0) == 91.0
