"""O5: the graph, the model calls and the ingest are instrumented; the instrumentation changes nothing observable."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from agentic_rag.app import RagApp
from agentic_rag.errors import RagError
from agentic_rag.graph.schemas import DispatchPlan
from agentic_rag.ingestion.loaders.base import Source
from agentic_rag.observability import NOOP, GuardedTelemetry, current_telemetry
from tests.fake_backend import CANARY, FakeBackend
from tests.fakes import CountingEmbeddings, InMemoryStore, ScriptedChatModel, make_config

CORPUS = Path(__file__).resolve().parents[1] / "fixtures" / "corpus"
QUESTION = "What temperature must the main bearing stay below?"


def build(
    tmp_path: Path,
    *,
    synth: ScriptedChatModel | None = None,
    dispatcher_model: ScriptedChatModel | None = None,
    backend: FakeBackend | None = None,
    capture: bool = False,
    queue_size: int = 1000,
    **cfg: Any,
) -> tuple[RagApp, FakeBackend, GuardedTelemetry]:
    backend = backend or FakeBackend()
    tel = GuardedTelemetry(backend, capture_content=capture, queue_size=queue_size)
    cfg.setdefault("dispatcher", {"strategy": "passthrough"})
    cfg.setdefault("agents", {"retry_initial_backoff_s": 0.0, "retry_max_backoff_s": 0.0, "retry_jitter": False})
    config = make_config(app={"data_dir": str(tmp_path / "data")}, ingest={"allowed_roots": [str(tmp_path / "in")]}, **cfg)
    app = RagApp.build(
        config,
        embeddings=CountingEmbeddings(),
        store=InMemoryStore(),
        chat_models={"dispatcher": dispatcher_model or ScriptedChatModel(), "synthesizer": synth or ScriptedChatModel()},
        telemetry=tel,
    )
    return app, backend, tel


async def seed(app: RagApp) -> None:
    await app.ingest([Source(kind="path", uri=str(CORPUS), path=CORPUS, trusted_root=CORPUS)])


async def test_the_default_telemetry_is_the_shared_no_op(tmp_path: Path) -> None:
    app = RagApp.build(
        make_config(app={"data_dir": str(tmp_path / "d")}),
        embeddings=CountingEmbeddings(),
        store=InMemoryStore(),
        chat_models={"dispatcher": ScriptedChatModel(), "synthesizer": ScriptedChatModel()},
    )
    assert app.telemetry is NOOP and current_telemetry() is NOOP
    app.close()  # a no-op, idempotent


async def test_one_trace_per_query_with_the_expected_structure(tmp_path: Path) -> None:
    app, backend, tel = build(tmp_path, synth=ScriptedChatModel(script=["The limit is 70 degrees [1]."]))
    await seed(app)
    backend.starts.clear(), backend.updates.clear(), backend.ends.clear()  # the ingest trace is checked elsewhere
    result = await app.query(QUESTION)
    roots = [s for s in backend.starts if s["parent"] is None]
    assert [r["name"] for r in roots] == ["rag.query"]
    assert {s["name"] for s in backend.starts} == {
        "rag.query", "dispatcher", "retrieval_agent", "embed", "aggregate", "synthesizer", "llm.synthesizer",
    }  # fmt: skip
    root = backend.span("rag.query")
    assert root["attrs"]["request_id"] == result.request_id
    assert root["attrs"]["status"] == "answered" and root["attrs"]["answer_mode"] == "llm"
    assert root["attrs"]["degraded"] is False and root["attrs"]["deadline_hit"] == "none"
    assert root["attrs"]["llm_calls"] == result.usage.llm_calls and root["attrs"]["citations"] == len(result.citations)
    assert root["attrs"]["input_tokens"] == result.usage.input_tokens
    assert root["attrs"]["output_tokens"] == result.usage.output_tokens
    assert root["attrs"]["question_chars"] == len(QUESTION) and root["attrs"]["answer_chars"] == len(result.answer)
    assert backend.span("retrieval_agent")["parent"] == "rag.query"
    assert backend.span("embed")["parent"] == "retrieval_agent" and backend.span("embed")["kind"] == "embedding"
    assert backend.span("llm.synthesizer")["parent"] == "synthesizer"
    assert backend.span("llm.synthesizer")["kind"] == "generation"
    assert len(backend.ends) == len(backend.starts), "every span that started also ended"
    assert tel.stats()["errors"] == 0 and tel.stats()["redacted_fields"] == 0, "no instrumentation field is rejected"


async def test_model_spans_carry_role_model_provider_and_token_usage(tmp_path: Path) -> None:
    reply = AIMessage(content="ok [1]", usage_metadata={"input_tokens": 120, "output_tokens": 9, "total_tokens": 129})
    app, backend, _ = build(tmp_path, synth=ScriptedChatModel(script=[reply]))
    await seed(app)
    await app.query(QUESTION)
    call = backend.span("llm.synthesizer")["attrs"]
    assert call["role"] == "synthesizer" and call["model"] == app.cfg.models.chat.model
    assert call["provider"] == app.cfg.models.chat.provider
    assert (call["input_tokens"], call["output_tokens"]) == (120, 9) and call["tokens_estimated"] is False
    embed = next(s for s in backend.spans("embed") if s["parent"] == "retrieval_agent")["attrs"]
    assert embed["role"] == "embed" and embed["model"] == app.cfg.models.embeddings.model
    assert embed["tokens_estimated"] is True  # an embedding call reports no usage: estimated from characters


async def test_retrieval_agents_report_counts_scores_attempts_and_latency(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path)
    await seed(app)
    await app.query(QUESTION)
    agent = backend.span("retrieval_agent")
    assert agent["kind"] == "retriever"
    attrs = agent["attrs"]
    assert attrs["task_id"] == "r0-0" and attrs["status"] == "ok" and attrs["attempts"] == 1
    assert attrs["hits"] >= 1 and 0 <= attrs["top_score"] <= 1 and attrs["latency_ms"] >= 0
    assert backend.span("aggregate")["attrs"]["agents_ok"] == 1


async def test_dispatcher_plan_and_model_call_are_reported(tmp_path: Path) -> None:
    plan = ScriptedChatModel(structured=[DispatchPlan(sub_questions=["bearing limit", "alarm level"])])
    app, backend, _ = build(tmp_path, dispatcher_model=plan, dispatcher={"strategy": "llm"})
    await seed(app)
    await app.query(QUESTION)
    node = backend.span("dispatcher")["attrs"]
    assert node["planned_tasks"] == 2 and node["plan_degraded"] is False
    assert backend.span("llm.dispatcher")["parent"] == "dispatcher"
    assert len(backend.spans("retrieval_agent")) == 2


# ------------------------------------------------------------------ errors, retries, budget, deadlines


async def test_a_transient_failure_shows_as_two_model_spans_the_first_with_an_error_code(tmp_path: Path) -> None:
    flaky = ScriptedChatModel(script=[ConnectionError("boom " + CANARY), "Fine [1]."])
    app, backend, _ = build(tmp_path, synth=flaky, agents={"agent_max_attempts": 2, "retry_initial_backoff_s": 0.0, "retry_max_backoff_s": 0.0, "retry_jitter": False})
    await seed(app)
    result = await app.query(QUESTION)
    assert result.status == "answered"
    calls = backend.spans("llm.synthesizer")
    assert len(calls) == 2 and calls[0]["error"] is True and calls[1]["error"] is False
    assert calls[0]["attrs"]["error_type"] == "ConnectionError"
    assert CANARY not in backend.everything(), "exception text must never be exported"


async def test_budget_exceeded_is_reported_on_the_model_span_and_the_trace_still_closes(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path, limits={"max_tokens_per_request": 5})
    await seed(app)
    result = await app.query(QUESTION)  # the budget stops the model call; the extractive fallback answers
    assert result.status == "extractive_fallback"
    assert any(s["error"] and s["attrs"].get("error_code") == "BUDGET_EXCEEDED" for s in backend.spans("llm.synthesizer") + backend.spans("embed"))
    root = backend.span("rag.query")["attrs"]
    assert root["status"] == "extractive_fallback" and root["answer_mode"] == "extractive" and root["degraded"] is True
    assert len(backend.ends) == len(backend.starts)


async def test_the_hard_deadline_closes_every_span_and_reports_the_deadline(tmp_path: Path) -> None:
    slow = ScriptedChatModel(delay_s=5.0)
    app, backend, _ = build(tmp_path, synth=slow)
    await seed(app)
    # Short deadlines are set after the build: the startup rule (soft + agent + synth timeouts fit the hard
    # deadline) is about real configs, and this test needs a model that outlives the hard deadline.
    app.cfg = make_config(
        app={"data_dir": str(tmp_path / "data")},
        dispatcher={"strategy": "passthrough"},
        limits={"soft_deadline_s": 0.2, "request_timeout_s": 0.6},
        agents={"agent_timeout_s": 0.3, "retry_initial_backoff_s": 0.0, "retry_max_backoff_s": 0.0, "retry_jitter": False},
    )
    result = await app.query(QUESTION)
    assert result.deadline_hit == "hard" and result.status == "extractive_fallback"
    assert backend.span("rag.query")["attrs"]["deadline_hit"] == "hard"
    assert len(backend.ends) == len(backend.starts)
    assert any(s["attrs"].get("error_code") == "CANCELLED" for s in map(backend._merged, backend.starts))


async def test_a_failing_request_records_the_error_code_on_the_root_and_still_raises(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path, limits={"extractive_fallback": False}, agents={"agent_max_attempts": 1})
    app.store.search = _raise_search  # type: ignore[method-assign]
    await seed(app)
    with pytest.raises(RagError) as info:
        await app.query(QUESTION)
    assert info.value.code == "ALL_AGENTS_FAILED"
    root = backend.span("rag.query")
    assert root["error"] is True and root["attrs"]["error_code"] == "ALL_AGENTS_FAILED"
    assert backend.span("retrieval_agent")["attrs"]["status"] == "failed"


async def _raise_search(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("store down " + CANARY)


# ------------------------------------------------------------------ privacy


async def test_the_canary_in_a_question_a_document_and_a_model_output_is_never_handed_to_the_backend(tmp_path: Path) -> None:
    inbox = tmp_path / "in"
    inbox.mkdir()
    (inbox / f"doc-{CANARY}.md").write_text(f"# Pumps\n\nThe bearing limit is 70 degrees. {CANARY} is the secret code word.\n")
    synth = ScriptedChatModel(script=[f"The code word is {CANARY} [1]."])
    app, backend, tel = build(tmp_path, synth=synth)
    await app.ingest([Source(kind="path", uri=str(inbox), path=inbox, trusted_root=inbox)])
    result = await app.query(f"What is {CANARY}? bearing limit")
    assert CANARY in result.answer and result.citations, "the canary really flows through the pipeline"
    assert CANARY not in backend.everything()
    assert all(u["input"] is None and u["output"] is None for u in backend.updates)
    assert str(inbox) not in backend.everything() and "doc-" not in backend.everything()
    assert tel.stats()["capture_content"] is False


async def test_with_capture_content_the_question_and_answer_are_sent_but_chunk_paths_never_are(tmp_path: Path) -> None:
    inbox = tmp_path / "in"
    inbox.mkdir()
    (inbox / "guide.md").write_text(f"# Pumps\n\nThe bearing limit is 70 degrees. {CANARY}.\n")
    app, backend, _ = build(tmp_path, synth=ScriptedChatModel(script=["It is 70 degrees [1]."]), capture=True)
    await app.ingest([Source(kind="path", uri=str(inbox), path=inbox, trusted_root=inbox)])
    await app.query(f"What is the bearing limit? {CANARY}")
    root = backend.span("rag.query")
    assert CANARY in root["input"] and "70 degrees" in root["output"]
    assert "70 degrees" in backend.span("llm.synthesizer")["input"] or CANARY in backend.span("llm.synthesizer")["input"]
    # content may name the sources (the prompt does); the metadata attributes never carry a path or a file name
    assert all(str(inbox) not in repr(s["attrs"]) and "guide" not in repr(s["attrs"]) for s in map(backend._merged, backend.starts))


# ------------------------------------------------------------------ nothing observable changes


async def test_results_are_identical_with_telemetry_on_off_or_broken(tmp_path: Path) -> None:
    results = []
    for mode in ("off", "on", "broken"):
        backend = FakeBackend()
        if mode == "broken":
            backend.fail = {"start", "update", "end", "flush"}
        reply = ScriptedChatModel(script=["The limit is 70 degrees [1]."])
        if mode == "off":
            config = make_config(app={"data_dir": str(tmp_path / mode)}, dispatcher={"strategy": "passthrough"})
            app = RagApp.build(
                config, embeddings=CountingEmbeddings(), store=InMemoryStore(),
                chat_models={"dispatcher": ScriptedChatModel(), "synthesizer": reply},
            )  # fmt: skip
        else:
            app, _, _ = build(tmp_path / mode, synth=reply, backend=backend)
        await seed(app)
        out = (await app.query(QUESTION)).model_dump()
        out.pop("request_id")
        results.append(out)
        app.close()
    assert results[0] == results[1] == results[2]


async def test_a_full_queue_drops_spans_and_the_request_is_unchanged(tmp_path: Path) -> None:
    app, backend, tel = build(tmp_path, queue_size=4, synth=ScriptedChatModel(script=["Fine [1]."]))
    await seed(app)
    result = await app.query(QUESTION)
    assert result.status == "answered"
    assert tel.stats()["spans_dropped"] > 0 and len(backend.starts) <= 4


async def test_concurrent_queries_get_separate_traces(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path)
    await seed(app)
    backend.starts.clear(), backend.updates.clear(), backend.ends.clear()
    await asyncio.gather(*(app.query(QUESTION) for _ in range(3)))
    roots = [s for s in backend.starts if s["name"] == "rag.query"]
    assert len(roots) == 3 and len({r["attrs"]["request_id"] for r in roots}) == 3
    for agent in (s for s in backend.starts if s["name"] == "retrieval_agent"):
        assert any(agent["parent"] is r["handle"] for r in roots)


# ------------------------------------------------------------------ ingest


async def test_one_trace_per_ingest_run_with_counts_only(tmp_path: Path) -> None:
    inbox = tmp_path / "in"
    inbox.mkdir()
    (inbox / f"secret-{CANARY}.md").write_text(f"# T\n\nBody text with {CANARY} inside it for the test.\n")
    app, backend, _ = build(tmp_path)
    report = await app.ingest([Source(kind="path", uri=str(inbox), path=inbox, trusted_root=inbox)])
    roots = [s for s in backend.starts if s["parent"] is None]
    assert [r["name"] for r in roots] == ["rag.ingest"]
    attrs = backend.span("rag.ingest")["attrs"]
    assert attrs["documents_seen"] == report.documents_seen == 1
    assert attrs["documents_ingested"] == 1 and attrs["chunks_upserted"] == report.chunks_upserted
    assert attrs["failures"] == 0 and attrs["reset"] is False
    assert CANARY not in backend.everything() and str(inbox) not in backend.everything()
    assert len(backend.ends) == len(backend.starts)


async def test_a_failing_ingest_reports_the_error_code_and_counts_failures(tmp_path: Path) -> None:
    inbox = tmp_path / "in"
    inbox.mkdir()
    (inbox / "bad.pdf").write_bytes(b"not a pdf")
    app, backend, _ = build(tmp_path)
    report = await app.ingest([Source(kind="path", uri=str(inbox), path=inbox, trusted_root=inbox)])
    assert report.failures
    assert backend.span("rag.ingest")["attrs"]["failures"] == len(report.failures)


# ------------------------------------------------------------------ lifecycle


async def test_close_shuts_down_once_and_never_raises(tmp_path: Path) -> None:
    app, backend, tel = build(tmp_path)
    app.close()
    app.close()
    assert len(backend.shutdowns) == 1
    with app.telemetry.span("after close") as span:  # a no-op now, never an error
        span.set(status="ok")
    assert backend.starts == []