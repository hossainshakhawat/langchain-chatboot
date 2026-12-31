"""retrieval_agent spans agree with their children on level and error code (issue #14)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import structlog.testing

from agentic_rag.errors import RagError
from agentic_rag.graph.schemas import DispatchPlan
from tests.fakes import CountingEmbeddings, ScriptedChatModel, make_config
from tests.integration.test_observability_graph import QUESTION, build, seed

ONE_TRY = {"agent_max_attempts": 1, "retry_initial_backoff_s": 0.0, "retry_max_backoff_s": 0.0, "retry_jitter": False}


class SlowEmbeddings(CountingEmbeddings):
    async def aembed_query(self, text: str) -> list[float]:
        await asyncio.sleep(5)
        return await super().aembed_query(text)


async def test_a_timed_out_agent_is_an_error_with_the_same_code_as_its_embed_child(tmp_path: Path) -> None:
    """QA: status timeout, level DEFAULT and error_code UPSTREAM_MODEL_ERROR while the embed child said TIMEOUT."""
    app, backend, _ = build(tmp_path)
    await seed(app)
    app._embeddings = SlowEmbeddings()  # type: ignore[assignment]
    app.cfg = make_config(
        app={"data_dir": str(tmp_path / "data")},
        dispatcher={"strategy": "passthrough"},
        agents={**ONE_TRY, "agent_timeout_s": 0.05},
        models={"embeddings": {"timeout_s": 0.05}},
    )
    with pytest.raises(RagError):
        await app.query(QUESTION)  # the only agent timed out: nothing to answer from
    agent, embed = backend.span("retrieval_agent"), [s for s in backend.spans("embed") if s["parent"] == "retrieval_agent"][0]
    assert agent["attrs"]["status"] == "timeout" and agent["error"] is False  # a result, not an exception ...
    assert agent["level"] == "ERROR" and agent["status_message"] == "TIMEOUT"  # ... but marked like its child
    assert agent["attrs"]["error_code"] == "TIMEOUT" == embed["attrs"]["error_code"]


async def test_a_search_timeout_is_timeout_on_the_span_and_the_public_code_everywhere_else(tmp_path: Path) -> None:
    """The distinction the docs state: only the span says TIMEOUT; the result, the log and the error keep the code.

    A search that times out (not the embedding) is classified by ``error_info`` as UPSTREAM_MODEL_ERROR. The span
    reports status=timeout with error_code=TIMEOUT; ``status=timeout`` and ``task_id`` correlate it with the result
    and the ``agent_finished`` log line, which carry UPSTREAM_MODEL_ERROR, and with the ALL_AGENTS_FAILED error.
    """
    plan = DispatchPlan(sub_questions=["bearing temperature", "alarm pressure"])
    app, backend, _ = build(
        tmp_path,
        dispatcher_model=ScriptedChatModel(structured=[plan]),
        synth=ScriptedChatModel(script=["The limit is 70 degrees [1]."]),
        dispatcher={"strategy": "llm"},
        agents={**ONE_TRY, "agent_timeout_s": 0.05},
        models={"embeddings": {"timeout_s": 0.05}},
    )
    await seed(app)
    real_search = app.store.search
    calls = 0

    async def search(vector: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:  # one of the two agents: the search hangs past agent_timeout_s
            await asyncio.sleep(5)
        return await real_search(vector, **kwargs)

    app.store.search = search  # type: ignore[method-assign]
    with structlog.testing.capture_logs() as logs:
        result = await app.query(QUESTION, include_trace=True)
    assert result.degraded is True and result.status == "answered"  # the sibling kept the query alive

    timed_out = [r for r in result.trace or [] if r.status == "timeout"]
    assert len(timed_out) == 1 and timed_out[0].error is not None
    assert timed_out[0].error.code == "UPSTREAM_MODEL_ERROR"  # the public code of the task result
    finished = [e for e in logs if e["event"] == "agent_finished" and e["task_id"] == timed_out[0].task_id]
    assert len(finished) == 1 and finished[0]["status"] == "timeout"
    assert finished[0]["error_code"] == "UPSTREAM_MODEL_ERROR"  # the completion log carries the same code
    spans = [s for s in backend.spans("retrieval_agent") if s["attrs"]["status"] == "timeout"]
    assert len(spans) == 1 and spans[0]["attrs"]["task_id"] == timed_out[0].task_id  # same task, found by task_id
    assert spans[0]["attrs"]["error_code"] == "TIMEOUT"  # only the span says TIMEOUT
    assert spans[0]["level"] == "ERROR" and spans[0]["status_message"] == "TIMEOUT"
    assert not [s for s in backend.spans("embed") if s["attrs"].get("error_code")]  # the embedding did not time out


async def test_when_the_only_agent_times_out_in_the_search_the_error_response_carries_the_public_code(
    tmp_path: Path,
) -> None:
    app, backend, _ = build(
        tmp_path, agents={**ONE_TRY, "agent_timeout_s": 0.05}, models={"embeddings": {"timeout_s": 0.05}}
    )
    await seed(app)

    async def hang(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(5)

    app.store.search = hang  # type: ignore[method-assign]
    with pytest.raises(RagError) as info:
        await app.query(QUESTION)
    assert info.value.code == "ALL_AGENTS_FAILED"
    assert info.value.details == {"statuses": ["timeout"], "error_codes": ["UPSTREAM_MODEL_ERROR"]}
    assert backend.span("retrieval_agent")["attrs"]["error_code"] == "TIMEOUT"  # the span's own code differs


async def test_a_failed_agent_is_an_error_with_its_classified_code(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path, agents=ONE_TRY)

    async def down(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("store down")

    app.store.search = down  # type: ignore[method-assign]
    await seed(app)
    with pytest.raises(RagError):
        await app.query(QUESTION)
    agent = backend.span("retrieval_agent")
    assert agent["attrs"]["status"] == "failed" and agent["attrs"]["error_code"] == "AGENT_CRASH"
    assert agent["level"] == "ERROR" and agent["status_message"] == "AGENT_CRASH"


async def test_an_agent_that_hit_the_budget_has_a_status_and_the_same_code_as_the_exception(tmp_path: Path) -> None:
    """QA: BUDGET_EXCEEDED agents were ERROR with no status field."""
    plan = DispatchPlan(sub_questions=["bearing temperature", "alarm pressure"])
    app, backend, _ = build(
        tmp_path, dispatcher_model=ScriptedChatModel(structured=[plan]), dispatcher={"strategy": "llm"},
        limits={"max_tokens_per_request": 5},
    )  # fmt: skip
    await seed(app)
    with pytest.raises(RagError) as info:
        await app.query(QUESTION)
    assert info.value.code == "BUDGET_EXCEEDED"
    agents = backend.spans("retrieval_agent")
    assert agents and all(a["error"] is True and a["attrs"]["error_code"] == "BUDGET_EXCEEDED" for a in agents)
    assert all(a["attrs"]["status"] == "failed" for a in agents)


async def test_a_successful_agent_has_no_level(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path, synth=ScriptedChatModel(script=["Answer [1]."]))
    await seed(app)
    await app.query(QUESTION)
    agent = backend.span("retrieval_agent")
    assert agent["attrs"]["status"] == "ok" and agent.get("level") is None and "error_code" not in agent["attrs"]
