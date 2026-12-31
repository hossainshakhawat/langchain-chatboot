"""Request ids never look like numbers, so a monitoring server cannot turn them into floats (issue #11)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.observability import GuardedTelemetry
from agentic_rag.runtime import new_request_id
from tests.fake_backend import FakeBackend
from tests.fakes import ScriptedChatModel
from tests.integration.test_observability_graph import QUESTION, build, seed


def looks_numeric(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        pass
    else:
        return True
    try:
        return isinstance(json.loads(value), int | float)
    except ValueError:
        return False


def test_a_request_id_never_looks_like_a_number() -> None:
    """QA: '965152243e52' arrived in Langfuse as the float 9.65152243e+60."""
    ids = [new_request_id() for _ in range(20_000)]
    assert not [i for i in ids if looks_numeric(i)]
    assert looks_numeric("965152243e52") and looks_numeric("123456789012")  # the helper does catch the bad shapes


def test_a_request_id_keeps_the_documented_shape_and_is_unique() -> None:
    ids = [new_request_id() for _ in range(2_000)]
    assert all(len(i) == 12 and all(c in "0123456789abcdef" for c in i) for i in ids)
    assert ids[0][0] in "abcdef" and len(set(ids)) == len(ids)


async def test_query_and_ingest_traces_carry_a_string_shaped_request_id(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path, synth=ScriptedChatModel(script=["The limit is 70 degrees [1]."]))
    await seed(app)
    result = await app.query(QUESTION)
    ingest_id = backend.span("rag.ingest")["attrs"]["request_id"]
    query_id = backend.span("rag.query")["attrs"]["request_id"]
    assert query_id == result.request_id
    assert not looks_numeric(ingest_id) and not looks_numeric(query_id)


@pytest.mark.parametrize("bad", ["965152243e52", "123456789012", "1e5000000000", "000000000000", "12345e6"])
def test_the_redactor_refuses_an_id_that_would_be_read_as_a_number(bad: str) -> None:
    backend = FakeBackend()
    tel = GuardedTelemetry(backend)
    with tel.span("rag.query", request_id=bad) as span:
        span.set(request_id=bad)
    assert "request_id" not in backend.span("rag.query")["attrs"]
    assert tel.stats()["redacted_fields"] == 2  # at start and at update: the value never left the facade


def test_a_hex_id_with_a_letter_first_passes_the_redactor() -> None:
    backend = FakeBackend()
    attrs: dict[str, Any] = {"request_id": "a65152243e52"}
    with GuardedTelemetry(backend).span("rag.query", **attrs):
        pass
    assert backend.span("rag.query")["attrs"]["request_id"] == "a65152243e52"
