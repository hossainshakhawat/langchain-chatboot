"""Degraded and failed runs are visible on the root span (issue #13)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.errors import RagError
from agentic_rag.observability import GuardedTelemetry
from agentic_rag.observability.logging import configure_logging
from tests.fake_backend import CANARY, FakeBackend
from tests.fakes import ScriptedChatModel
from tests.integration.test_graph import plan
from tests.integration.test_observability_graph import QUESTION, build, seed

FAST = {"agent_max_attempts": 2, "retry_initial_backoff_s": 0.0, "retry_max_backoff_s": 0.0, "retry_jitter": False}


async def test_a_clean_answer_keeps_the_default_level(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path, synth=ScriptedChatModel(script=["The limit is 70 degrees [1]."]))
    await seed(app)
    await app.query(QUESTION)
    root = backend.span("rag.query")
    assert root.get("level") is None and root.get("status_message") is None and root["error"] is False


async def test_an_extractive_fallback_is_a_warning_with_its_status_as_text(tmp_path: Path) -> None:
    """QA: the root of a degraded run was DEFAULT, with the status only in metadata."""
    app, backend, _ = build(tmp_path, limits={"max_tokens_per_request": 5})
    await seed(app)
    result = await app.query(QUESTION)
    assert result.status == "extractive_fallback"
    root = backend.span("rag.query")
    assert root["level"] == "WARNING" and root["status_message"] == "extractive_fallback" and root["error"] is False


async def test_a_degraded_answer_is_a_warning(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path, synth=ScriptedChatModel(script=["[1]"]))  # no answer: degraded insufficient
    await seed(app)
    result = await app.query(QUESTION)
    assert result.degraded is True
    root = backend.span("rag.query")
    assert root["level"] == "WARNING" and root["status_message"] == "degraded"


async def test_an_honest_refusal_is_not_a_warning(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path, synth=ScriptedChatModel(script=["NOT_FOUND"]))
    await seed(app)
    result = await app.query(QUESTION)
    assert result.status == "insufficient_evidence" and result.degraded is False
    assert backend.span("rag.query").get("level") is None


async def test_an_error_span_under_a_recovered_run_marks_the_root_as_a_warning(tmp_path: Path) -> None:
    """QA's hp051: a failed model call followed by a good retry showed a red span inside a green trace."""
    flaky = ScriptedChatModel(script=[ConnectionError("boom " + CANARY), "Fine [1]."])
    app, backend, _ = build(tmp_path, synth=flaky, agents=FAST)
    await seed(app)
    result = await app.query(QUESTION)
    assert result.status == "answered" and result.degraded is False
    root = backend.span("rag.query")
    assert root["level"] == "WARNING" and root["status_message"] == "child_error" and root["error"] is False
    assert CANARY not in backend.everything()


async def test_the_explicit_degraded_text_wins_over_the_child_error_text(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path, limits={"max_tokens_per_request": 5})
    await seed(app)
    await app.query(QUESTION)  # the budget makes the synthesizer span an error under the root
    assert any(s["error"] for s in map(backend._merged, backend.starts) if s["name"] != "rag.query")
    assert backend.span("rag.query")["status_message"] == "extractive_fallback"


async def test_a_failing_request_has_an_error_root_with_the_code_as_text(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path, limits={"extractive_fallback": False}, agents={"agent_max_attempts": 1})

    async def down(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("store down " + CANARY)

    app.store.search = down  # type: ignore[method-assign]
    await seed(app)
    with pytest.raises(RagError):
        await app.query(QUESTION)
    root = backend.span("rag.query")
    assert root["error"] is True and root["status_message"] == "ALL_AGENTS_FAILED"
    assert CANARY not in backend.everything()


async def test_a_failed_model_call_has_a_status_text_with_a_code_or_the_word_exception(tmp_path: Path) -> None:
    flaky = ScriptedChatModel(script=[ConnectionError("boom"), "Fine [1]."])
    app, backend, _ = build(tmp_path, synth=flaky, agents=FAST)
    await seed(app)
    await app.query(QUESTION)
    first, second = backend.spans("llm.synthesizer")
    assert first["error"] is True and first["status_message"] == "exception" and first["attrs"]["error_type"] == "ConnectionError"
    assert second.get("status_message") is None
    budget = build(tmp_path / "b", limits={"max_tokens_per_request": 5})
    await seed(budget[0])
    await budget[0].query(QUESTION)
    assert any(s.get("status_message") == "BUDGET_EXCEEDED" for s in map(budget[1]._merged, budget[1].starts))


def test_a_child_error_marks_the_root_only_once_and_never_overrides_a_level_set_by_hand() -> None:
    backend = FakeBackend()
    tel = GuardedTelemetry(backend)
    with tel.span("rag.query"):
        for _ in range(3):
            with pytest.raises(ValueError), tel.span("embed"):
                raise ValueError("x")
    root = backend.span("rag.query")
    assert root["level"] == "WARNING" and root["status_message"] == "child_error"
    assert [u for u in backend.updates if u["handle"] is backend.starts[0]["handle"] and u["level"]] != []

    backend2 = FakeBackend()
    tel2 = GuardedTelemetry(backend2)
    with tel2.span("rag.query") as span:
        span.level("WARNING", "degraded")
        with pytest.raises(ValueError), tel2.span("embed"):
            raise ValueError("x")
    assert backend2.span("rag.query")["status_message"] == "degraded"

    backend3 = FakeBackend()
    tel3 = GuardedTelemetry(backend3)
    with pytest.raises(ValueError), tel3.span("rag.query"):
        with pytest.raises(ValueError), tel3.span("embed"):
            raise ValueError("x")
        raise ValueError("y")
    root3 = backend3.span("rag.query")
    assert root3["error"] is True and root3["status_message"] == "exception"


def retry_and_finish_events(out: str) -> tuple[dict[str, Any], dict[str, Any]]:
    events = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    [retry] = [e for e in events if e["event"] == "retry_scheduled"]
    [finished] = [e for e in events if e["event"] == "query_finished"]
    return retry, finished


@pytest.mark.parametrize("stage", ["synthesizer", "retrieval_agent", "dispatcher"])
async def test_a_retry_names_the_query_it_belongs_to(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], stage: str
) -> None:
    """Review: a recovered query logged retry_scheduled without a request_id, so with overlapping requests the
    retry could not be tied to its query."""
    configure_logging(level="INFO", fmt="json")
    blip = ConnectionError("boom " + CANARY)
    if stage == "synthesizer":
        app, _, _ = build(tmp_path, synth=ScriptedChatModel(script=[blip, "Fine [1]."]), agents=FAST)
    elif stage == "dispatcher":
        model = ScriptedChatModel(structured=[blip, plan(QUESTION)])
        app, _, _ = build(tmp_path, dispatcher_model=model, dispatcher={"strategy": "llm"}, agents=FAST)
    else:
        app, _, _ = build(tmp_path, synth=ScriptedChatModel(script=["Fine [1]."]), agents=FAST)
    await seed(app)
    if stage == "retrieval_agent":
        app.embeddings.fail.append(blip)  # type: ignore[attr-defined]
    capsys.readouterr()  # only this query's lines
    result = await app.query(QUESTION)
    retry, finished = retry_and_finish_events(capsys.readouterr().out)
    assert retry["request_id"] == finished["request_id"] == result.request_id
    assert CANARY not in json.dumps(retry)


async def test_a_retry_after_an_upstream_error_is_logged_without_the_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flaky = ScriptedChatModel(script=[ConnectionError("boom " + CANARY), "Fine [1]."])
    app, _, _ = build(tmp_path, synth=flaky, agents=FAST)
    await seed(app)
    await app.query(QUESTION)
    out = capsys.readouterr().out
    assert "retry_scheduled" in out and "ConnectionError" in out and "UPSTREAM_MODEL_ERROR" in out
    assert CANARY not in out
