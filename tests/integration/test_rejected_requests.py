"""Rejected requests leave a root span with the error code (issue #12)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agentic_rag.app import RagApp
from agentic_rag.errors import RagError
from agentic_rag.observability import GuardedTelemetry
from agentic_rag.store.chroma import ChromaChunkStore
from tests.fake_backend import CANARY, FakeBackend
from tests.fakes import CountingEmbeddings, ScriptedChatModel, make_config
from tests.integration.test_observability_graph import QUESTION, build, seed


def roots(backend: FakeBackend) -> list[dict[str, Any]]:
    return [backend.span(s["name"]) for s in backend.starts if s["parent"] is None]


@pytest.mark.parametrize(
    ("kwargs", "question"),
    [
        ({}, "   "),
        ({}, "x" * 2001),
        ({"top_k": 0}, QUESTION),
        ({"max_agents": 0}, QUESTION),
        ({"filters": {"not_allowed": "v"}}, QUESTION),
    ],
)
async def test_a_rejected_query_leaves_one_error_root_with_the_code_and_nothing_else(
    tmp_path: Path, kwargs: dict[str, Any], question: str
) -> None:
    app, backend, _ = build(tmp_path)
    with pytest.raises(RagError) as info:
        await app.query(question, **kwargs)
    assert info.value.code == "INVALID_REQUEST"
    [root] = roots(backend)
    assert root["name"] == "rag.query" and root["error"] is True
    assert root["attrs"]["error_code"] == "INVALID_REQUEST" and root["attrs"]["question_chars"] == len(question)
    assert len(backend.starts) == 1  # no model call, no child span: the request never ran
    assert len(backend.ends) == 1


async def test_the_rejected_trace_carries_no_question_text(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path, capture=True)
    with pytest.raises(RagError):
        await app.query(CANARY + "x" * 2001)
    assert CANARY not in backend.everything()


async def test_the_trace_id_of_a_rejected_query_is_logged_so_the_run_can_be_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    app, backend, _ = build(tmp_path)
    with pytest.raises(RagError):
        await app.query("")
    [root] = roots(backend)
    out = capsys.readouterr().out
    assert "query_rejected" in out and f"request_id={root['attrs']['request_id']}" in out


async def test_a_model_override_the_guard_rejects_is_traced_with_its_code_too(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path)
    remote = {"synthesizer": {"base_url": "https://api.example.com"}}
    with pytest.raises(RagError) as info:
        await app.query(QUESTION, model_overrides=remote)
    assert info.value.code == "PRIVACY_VIOLATION"
    [root] = roots(backend)
    assert root["attrs"]["error_code"] == "PRIVACY_VIOLATION" and "example.com" not in backend.everything()


async def test_a_valid_query_still_makes_exactly_one_root(tmp_path: Path) -> None:
    app, backend, _ = build(tmp_path, synth=ScriptedChatModel(script=["Answer [1]."]))
    await seed(app)
    backend.starts.clear(), backend.updates.clear(), backend.ends.clear()
    result = await app.query(QUESTION)
    assert [r["name"] for r in roots(backend)] == ["rag.query"] and roots(backend)[0]["attrs"]["request_id"] == result.request_id


def test_an_embedding_mismatch_at_startup_leaves_a_startup_root_with_the_code(tmp_path: Path) -> None:
    ChromaChunkStore(tmp_path / "data" / "chroma", "default", embedding_model="model-one")
    backend = FakeBackend()
    tel = GuardedTelemetry(backend)
    cfg = make_config(app={"data_dir": str(tmp_path / "data")}, models={"embeddings": {"model": "model-two"}})
    with pytest.raises(RagError) as info:
        RagApp.build(cfg, embeddings=CountingEmbeddings(), chat_models={}, telemetry=tel)
    assert info.value.code == "EMBEDDING_MISMATCH"
    [root] = roots(backend)
    assert root["name"] == "rag.startup" and root["error"] is True
    assert root["attrs"]["error_code"] == "EMBEDDING_MISMATCH"
    assert backend.shutdowns == [], "an injected telemetry belongs to the caller: it is not shut down here"


def test_a_startup_failure_flushes_the_telemetry_the_app_built_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI never reaches ``close()`` when ``build`` raises, so the app that made the telemetry ends it."""
    ChromaChunkStore(tmp_path / "data" / "chroma", "default", embedding_model="model-one")
    backend = FakeBackend()
    monkeypatch.setattr("agentic_rag.app.build_telemetry", lambda cfg: GuardedTelemetry(backend))
    cfg = make_config(app={"data_dir": str(tmp_path / "data")}, models={"embeddings": {"model": "model-two"}})
    with pytest.raises(RagError):
        RagApp.build(cfg, embeddings=CountingEmbeddings(), chat_models={})
    assert len(backend.shutdowns) == 1 and roots(backend)[0]["name"] == "rag.startup"


def test_failures_before_the_telemetry_exists_leave_no_trace_by_design(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard decides whether telemetry may exist at all (a rejected observability host must not be contacted)."""
    built: list[Any] = []
    monkeypatch.setattr("agentic_rag.app.build_telemetry", lambda cfg: built.append(cfg))
    cfg = make_config(models={"chat": {"provider": "ollama", "model": "m", "base_url": "https://api.example.com"}})
    with pytest.raises(RagError) as info:
        RagApp.build(cfg, embeddings=CountingEmbeddings(), chat_models={})
    assert info.value.code == "PRIVACY_VIOLATION" and built == []
