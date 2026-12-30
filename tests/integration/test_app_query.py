"""M1.11: RagApp.query validation and end-to-end behaviour with real Chroma and ingestion (rows X6, X8, X10)."""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import pytest
import structlog

from agentic_rag.app import RagApp
from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import Source
from tests.conftest import NonLoopbackBlocked
from tests.fakes import CountingEmbeddings, InMemoryStore, ScriptedChatModel, make_config

CORPUS = Path(__file__).resolve().parents[1] / "fixtures" / "corpus"


def cfg_for(tmp_path: Path, **overrides: Any) -> Any:
    overrides.setdefault("dispatcher", {"strategy": "passthrough"})
    return make_config(app={"data_dir": str(tmp_path / "data")}, ingest={"allowed_roots": [str(tmp_path / "inbox")]}, **overrides)


async def built_app(tmp_path: Path, synth: ScriptedChatModel | None = None, **cfg: Any) -> RagApp:
    chat = {"dispatcher": ScriptedChatModel(), "synthesizer": synth or ScriptedChatModel()}
    app = RagApp.build(cfg_for(tmp_path, **cfg), embeddings=CountingEmbeddings(), chat_models=chat)
    await app.ingest([Source(kind="path", uri=str(CORPUS), path=CORPUS, trusted_root=CORPUS)])
    return app


async def test_query_answers_with_citations_that_resolve_to_stored_chunks(tmp_path: Path) -> None:
    app = await built_app(tmp_path, ScriptedChatModel(script=["The bearing limit is 70 degrees Celsius [1]."]))
    result = await app.query("What temperature must the main bearing stay below?")
    assert result.status == "answered" and result.citations
    stored = app.store.existing_ids([c.chunk_id for c in result.citations])
    assert stored == {c.chunk_id for c in result.citations}
    top = result.citations[0]
    assert top.source.endswith("pump_station_guide.md") or top.source.endswith("maintenance_handbook.pdf")


async def test_filter_key_not_whitelisted_rejected(tmp_path: Path) -> None:
    app = await built_app(tmp_path)
    with pytest.raises(RagError) as info:
        await app.query("anything?", filters={"title": "x"})
    assert info.value.code == "INVALID_REQUEST" and info.value.details["key"] == "title"
    ok = await app.query("anything about pumps?", filters={"loader": "text"})
    assert all(c.source.endswith((".md", ".txt")) for c in ok.citations)


async def test_filters_narrow_results_to_the_requested_loader(tmp_path: Path) -> None:
    app = await built_app(tmp_path, ScriptedChatModel(script=["Spare parts are listed [1]."]))
    result = await app.query("spare parts gasket kit", filters={"loader": "pdf"}, include_trace=True)
    assert result.trace and all(c.metadata["loader"] == "pdf" for t in result.trace for c in t.chunks)


async def test_request_validation(tmp_path: Path) -> None:
    app = await built_app(tmp_path)
    for kwargs in (
        {"question": ""}, {"question": "   "}, {"question": "x" * 2001}, {"question": "ok?", "top_k": 0},
        {"question": "ok?", "max_agents": 0}, {"question": "ok?", "top_k": 10_000},
    ):  # fmt: skip
        with pytest.raises(RagError) as info:
            await app.query(**kwargs)
        assert info.value.code == "INVALID_REQUEST", kwargs


async def test_query_model_override_goes_through_the_privacy_guard(tmp_path: Path) -> None:
    app = await built_app(tmp_path)
    with pytest.raises(RagError) as info:
        await app.query("ok?", model_overrides={"synthesizer": {"base_url": "http://8.8.8.8:11434"}})
    assert info.value.code == "PRIVACY_VIOLATION" and info.value.details["kind"] == "endpoint"


async def test_max_agents_and_top_k_reach_the_graph(tmp_path: Path) -> None:
    app = await built_app(tmp_path, ScriptedChatModel(), retrieval={"top_k": 5})
    result = await app.query("pump alarm", top_k=2, include_trace=True)
    assert result.trace and len(result.trace[0].chunks) == 2


async def test_empty_index_abstains_without_calling_the_model(tmp_path: Path) -> None:
    synth = ScriptedChatModel()
    app = RagApp.build(
        cfg_for(tmp_path), embeddings=CountingEmbeddings(), store=InMemoryStore(),
        chat_models={"dispatcher": ScriptedChatModel(), "synthesizer": synth},
    )  # fmt: skip
    result = await app.query("what is anything?")
    assert result.status == "insufficient_evidence" and synth.call_count == 0


async def test_logs_never_contain_chunk_text_at_info(tmp_path: Path) -> None:
    question = "What temperature must the main bearing stay below?"
    with structlog.testing.capture_logs() as logs:
        app = await built_app(tmp_path, ScriptedChatModel(script=["The limit is 70 degrees [1]."]))
        result = await app.query(question)
    assert result.citations
    dump = repr(logs)
    for citation in result.citations:
        assert citation.snippet[:40] not in dump
    assert question not in dump and "bearing temperature" not in dump
    assert "query_started" in dump and "question_sha8" in dump and "ingest_finished" in dump


async def test_full_pipeline_opens_no_non_loopback_socket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real Chroma, real LangGraph, fake models, ingest plus query under the autouse socket block."""
    attempts: list[object] = []
    real_connect = socket.socket.connect

    def spy(self: socket.socket, address: object) -> object:
        attempts.append(address)
        return real_connect(self, address)  # the autouse fixture's patched connect: raises for non-loopback

    monkeypatch.setattr(socket.socket, "connect", spy)
    app = await built_app(tmp_path, ScriptedChatModel(script=["Fine [1]."]))
    result = await app.query("fog signal at the lighthouse")
    assert result.status in {"answered", "insufficient_evidence"}
    for address in attempts:
        host = address[0] if isinstance(address, tuple) else address
        assert host in ("127.0.0.1", "::1", "localhost") or isinstance(address, str), address
    with pytest.raises(NonLoopbackBlocked):
        socket.create_connection(("93.184.216.34", 80), timeout=1)  # the fixture really is active
