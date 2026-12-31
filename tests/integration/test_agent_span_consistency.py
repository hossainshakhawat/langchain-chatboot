"""retrieval_agent spans agree with their children on level and error code (issue #14)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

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
