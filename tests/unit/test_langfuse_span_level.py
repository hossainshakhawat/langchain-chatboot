"""The Langfuse adapter carries a span's level and status text, and the export filter checks the text (prepares #13)."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("langfuse")
pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2")

from agentic_rag.observability.langfuse_backend import export_filter  # noqa: E402
from tests.fake_langfuse import fake_langfuse  # noqa: E402
from tests.unit.test_langfuse_backend import CANARY, attrs_of, spans_of, telemetry  # noqa: E402

PREFIX = "langfuse.observation."


@pytest.fixture(autouse=True)
def fresh_sdk() -> Iterator[None]:
    yield
    from langfuse._client.resource_manager import LangfuseResourceManager

    LangfuseResourceManager.reset()


def dropped(attributes: dict[str, Any]) -> set[str]:
    params = SimpleNamespace(spans={"s": SimpleNamespace(attributes=attributes)})
    patch = export_filter(False)(params=params).span_patches.get("s")
    return set(patch.delete_attributes) if patch else set()


@pytest.mark.parametrize("text", ["degraded", "extractive_fallback", "BUDGET_EXCEEDED", "child_error", "exception"])
def test_a_known_status_string_or_error_code_is_kept(text: str) -> None:
    assert dropped({f"{PREFIX}status_message": text}) == set()


@pytest.mark.parametrize(
    "text",
    [f"failed {CANARY}", "has spaces", "x" * 80, "", "Mixed_Case", "a\nb", 3, "confidential", "CONFIDENTIAL", "a1_b2"],
)
def test_any_other_status_text_is_deleted(text: Any) -> None:
    assert dropped({f"{PREFIX}status_message": text}) == {f"{PREFIX}status_message"}


def test_the_level_and_the_status_text_are_exported() -> None:
    with fake_langfuse() as server:
        tel = telemetry(server.url, capture=False)
        with tel.span("rag.query", request_id="a1b2c3") as root:
            root.level("WARNING", "degraded")
        tel.flush()
        assert server.wait_for(1)
        tel.shutdown()
        [span] = [s for s in spans_of(server) if s.name == "rag.query"]
        attrs = attrs_of(span)
        assert attrs[f"{PREFIX}level"] == "WARNING" and attrs[f"{PREFIX}status_message"] == "degraded"


def test_a_lowercase_canary_as_status_text_never_reaches_the_collector() -> None:
    """Review: 'confidential' passed as the status text arrived unchanged with content capture off."""
    with fake_langfuse() as server:
        tel = telemetry(server.url, capture=False)
        with tel.span("rag.query", request_id="a1b2c3") as root:
            root.level("WARNING", "confidential")
        tel.flush()
        assert server.wait_for(1)
        tel.shutdown()
        [span] = [s for s in spans_of(server) if s.name == "rag.query"]
        attrs = attrs_of(span)
        assert attrs[f"{PREFIX}level"] == "WARNING" and f"{PREFIX}status_message" not in attrs
        assert "confidential" not in repr(attrs)
