"""A span can carry a level and a short status text (prepares #13, #14 and #15; no caller uses it yet)."""

from __future__ import annotations

from typing import Any

import pytest

from agentic_rag.observability import NOOP, GuardedTelemetry
from tests.fake_backend import CANARY, FakeBackend


def tel_and_backend() -> tuple[GuardedTelemetry, FakeBackend]:
    backend = FakeBackend()
    return GuardedTelemetry(backend), backend


@pytest.mark.parametrize(("level", "message"), [("WARNING", "degraded"), ("ERROR", "UPSTREAM_MODEL_ERROR"), ("WARNING", None)])
def test_a_level_and_a_status_text_reach_the_backend(level: str, message: str | None) -> None:
    tel, backend = tel_and_backend()
    with tel.span("rag.query") as span:
        span.level(level, message)
    root = backend.span("rag.query")
    assert root["level"] == level and root.get("status_message") == message
    assert tel.stats()["redacted_fields"] == 0


@pytest.mark.parametrize("message", [f"degraded {CANARY}", "has spaces", "x" * 80, "", "Mixed_Case", "ünïcode", "a\nb"])
def test_a_status_text_that_is_not_a_code_or_an_enum_is_dropped_and_counted(message: str) -> None:
    tel, backend = tel_and_backend()
    with tel.span("rag.query") as span:
        span.level("WARNING", message)
    root = backend.span("rag.query")
    assert root["level"] == "WARNING" and root.get("status_message") is None
    assert tel.stats()["redacted_fields"] == 1 and CANARY not in backend.everything()


@pytest.mark.parametrize("level", ["FATAL", "warning", "", "DEFAULT", CANARY])
def test_a_level_other_than_warning_or_error_is_refused(level: str) -> None:
    tel, backend = tel_and_backend()
    with tel.span("rag.query") as span:
        span.level(level, "degraded")
    assert backend.span("rag.query").get("level") is None
    assert tel.stats()["redacted_fields"] >= 1 and CANARY not in backend.everything()


def test_a_backend_that_raises_on_update_never_reaches_the_caller() -> None:
    tel, backend = tel_and_backend()
    backend.fail.add("update")
    with tel.span("rag.query") as span:
        span.level("ERROR", "INTERNAL")
    assert tel.stats()["errors"] >= 1


def test_the_no_op_span_accepts_a_level() -> None:
    with NOOP.span("rag.query") as span:
        assert span.level("WARNING", "degraded") is None


def test_an_exception_marks_the_span_as_an_error_with_a_status_text() -> None:
    tel, backend = tel_and_backend()
    with pytest.raises(ValueError), tel.span("rag.query"):
        raise ValueError("boom")
    root: dict[str, Any] = backend.span("rag.query")
    assert root["error"] is True and root["status_message"] == "exception" and CANARY not in backend.everything()
