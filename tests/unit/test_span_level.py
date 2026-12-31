"""A span can carry a level and a short status text (prepares #13, #14 and #15; no caller uses it yet)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

import agentic_rag
from agentic_rag.errors import ERROR_CODES, RagError
from agentic_rag.observability import NOOP, GuardedTelemetry
from agentic_rag.observability.telemetry import STATUS_TEXTS, is_status_text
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


@pytest.mark.parametrize(
    "message",
    [
        f"degraded {CANARY}",
        "has spaces",
        "x" * 80,
        "",
        "Mixed_Case",
        "ünïcode",
        "a\nb",
        "confidential",  # review: a lowercase word is not necessarily a status
        "CONFIDENTIAL",  # nor an uppercase one an error code
        "a1_b2",
        "degraded_x",
        "BUDGET_EXCEEDED2",
    ],
)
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


def test_an_error_code_outside_the_known_set_becomes_just_exception() -> None:
    tel, backend = tel_and_backend()
    with pytest.raises(RagError), tel.span("rag.query"):
        raise RagError("CONFIDENTIAL_PLUGIN_CODE", "boom")
    root: dict[str, Any] = backend.span("rag.query")
    assert root["error"] is True and root["status_message"] == "exception"


@pytest.mark.parametrize("code", sorted(ERROR_CODES))
def test_every_known_error_code_is_a_valid_status_text(code: str) -> None:
    assert is_status_text(code)


@pytest.mark.parametrize("text", sorted(STATUS_TEXTS))
def test_every_known_status_string_is_a_valid_status_text(text: str) -> None:
    assert is_status_text(text)


@pytest.mark.parametrize("value", ["confidential", "CONFIDENTIAL", "Degraded", "", None, 3, ["degraded"], b"degraded"])
def test_nothing_else_is_a_status_text(value: object) -> None:
    assert not is_status_text(value)


def _codes_written_in_the_source() -> set[str]:
    """Every literal error code the source hands to RagError, ErrorInfo or a RagError subclass's ``super().__init__``."""
    root = Path(agentic_rag.__file__).parent
    found: set[str] = set()
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            if name in ("RagError", "ErrorInfo", "__init__") and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str) and first.value.isupper():
                    found.add(first.value)
            found.update(
                kw.value.value
                for kw in node.keywords
                if name == "ErrorInfo"
                and kw.arg == "code"
                and isinstance(kw.value, ast.Constant)
                and isinstance(kw.value.value, str)
            )
    return found


def test_the_known_codes_cover_every_code_the_source_raises_and_every_http_mapped_code() -> None:
    """The list is hand-kept; a new code that is missing would show as the status text ``exception``."""
    from agentic_rag.api import STATUS

    written = _codes_written_in_the_source()
    assert {"BUDGET_EXCEEDED", "UPSTREAM_MODEL_ERROR", "PATH_NOT_ALLOWED", "AGENT_CRASH"} <= written  # the scan works
    assert written - ERROR_CODES == set()
    assert set(STATUS) - ERROR_CODES == set()
    assert {"TIMEOUT", "CANCELLED"} <= ERROR_CODES  # the two the facade sets from exception types
