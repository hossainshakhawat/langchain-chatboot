"""The OpenTelemetry batch-processor variables (``OTEL_BSP_*``) are not read.

The SDK builds an OpenTelemetry ``BatchSpanProcessor`` that takes its queue size from ``OTEL_BSP_MAX_QUEUE_SIZE``.
With 100 and 300 spans a QA probe saw 164 exported and 136 pending ("Queue full, dropping Span" in the SDK log), and
a value below the batch size of 64 made the constructor raise ``ValueError``, so monitoring turned itself off with
only a ``langfuse_unavailable`` warning. The variables are removed while the client is built and put back after,
also when the construction raises. The facade's own ``queue_size`` is the only bound.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import pytest

pytest.importorskip("langfuse")

from agentic_rag.observability import GuardedTelemetry  # noqa: E402
from agentic_rag.observability.factory import build_telemetry  # noqa: E402
from tests.fake_langfuse import FakeLangfuse, fake_langfuse  # noqa: E402
from tests.fakes import make_config  # noqa: E402

KEYS = {"LANGFUSE_PUBLIC_KEY": "pk-lf-" + "abcd1234efgh", "LANGFUSE_SECRET_KEY": "sk-lf-" + "wxyz5678ijkl"}  # pragma: allowlist secret
BSP = (
    "OTEL_BSP_MAX_QUEUE_SIZE", "OTEL_BSP_MAX_EXPORT_BATCH_SIZE", "OTEL_BSP_SCHEDULE_DELAY", "OTEL_BSP_EXPORT_TIMEOUT",
)  # fmt: skip


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in [n for n in os.environ if n.startswith("OTEL_BSP_")]:
        monkeypatch.delenv(name)
    yield
    from langfuse._client.resource_manager import LangfuseResourceManager

    LangfuseResourceManager.reset()


def build(server: FakeLangfuse, **lf: Any) -> Any:
    cfg = make_config(observability={"langfuse": {"enabled": True, "host": server.url, **lf}})
    return build_telemetry(cfg, KEYS)


def emit(tel: GuardedTelemetry, n: int) -> None:
    for _ in range(n):
        with tel.span("rag.query", request_id="abcd1234"):
            pass


def test_a_small_queue_size_in_the_environment_does_not_drop_spans() -> None:
    os.environ["OTEL_BSP_MAX_QUEUE_SIZE"] = "100"
    try:
        with fake_langfuse() as server:
            server.delay_s = 0.2  # a busy exporter: the SDK queue fills while the first batch is on the wire
            tel = build(server, queue_size=1000, flush_timeout_s=5, export_timeout_s=5)
            assert isinstance(tel, GuardedTelemetry)
            emit(tel, 300)
            tel.flush()
            stats = tel.stats()
            tel.shutdown()
    finally:
        os.environ.pop("OTEL_BSP_MAX_QUEUE_SIZE", None)
    assert (stats["spans_exported"], stats["spans_dropped"], stats["pending"]) == (300, 0, 0), stats


@pytest.mark.parametrize("name", BSP)
def test_a_value_the_processor_would_refuse_does_not_turn_monitoring_off(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, "10" if name.endswith("QUEUE_SIZE") else "0")  # below the batch size 64 / not positive
    with fake_langfuse() as server:
        tel = build(server)
        assert isinstance(tel, GuardedTelemetry), "monitoring is on, not the silent no-op"
        emit(tel, 3)
        tel.flush()
        assert server.wait_for(1)
        assert tel.stats()["spans_exported"] == 3
        tel.shutdown()


def test_the_operators_variables_are_restored_after_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    for i, name in enumerate(BSP):
        monkeypatch.setenv(name, f"{1000 + i}")
    with fake_langfuse() as server:
        tel = build(server)
        assert {n: os.environ.get(n) for n in BSP} == {n: f"{1000 + i}" for i, n in enumerate(BSP)}
        tel.shutdown()


def test_the_variables_are_restored_also_when_construction_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    import agentic_rag.observability.langfuse_backend as lb

    seen: list[bool] = []

    class Boom:
        def __init__(self, **kwargs: Any) -> None:
            seen.append("OTEL_BSP_MAX_QUEUE_SIZE" in os.environ)  # an assertion here would be swallowed below
            raise RuntimeError("constructor failed")

    monkeypatch.setenv("OTEL_BSP_MAX_QUEUE_SIZE", "500")
    monkeypatch.setattr(lb, "Langfuse", Boom)
    with fake_langfuse() as server:
        tel = build(server)
    assert seen == [False], "removed while the client is being built"
    assert tel.enabled is False
    assert os.environ["OTEL_BSP_MAX_QUEUE_SIZE"] == "500"
