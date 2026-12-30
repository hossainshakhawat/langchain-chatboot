"""O5: the HTTP wrapper with monitoring: /health counters, one trace per request, shutdown closes the telemetry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from agentic_rag.api import create_app
from agentic_rag.app import RagApp
from agentic_rag.ingestion.loaders.base import Source
from agentic_rag.observability import GuardedTelemetry
from tests.fake_backend import CANARY, FakeBackend
from tests.fakes import CountingEmbeddings, InMemoryStore, ScriptedChatModel, make_config

CORPUS = Path(__file__).resolve().parents[1] / "fixtures" / "corpus"
GOOD = {"Host": "127.0.0.1:8080"}


def make(tmp_path: Path, *, observed: bool) -> tuple[Any, RagApp, FakeBackend]:
    backend = FakeBackend()
    config = make_config(
        app={"data_dir": str(tmp_path / "data")},
        dispatcher={"strategy": "passthrough"},
        ingest={"allowed_roots": [str(CORPUS)]},
    )
    rag = RagApp.build(
        config,
        embeddings=CountingEmbeddings(),
        store=InMemoryStore(),
        chat_models={"dispatcher": ScriptedChatModel(), "synthesizer": ScriptedChatModel()},
        telemetry=GuardedTelemetry(backend, queue_size=50) if observed else None,
    )
    return create_app(rag, config, env={}), rag, backend


def client(app: Any) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8080")


async def test_health_is_unchanged_when_monitoring_is_off(tmp_path: Path) -> None:
    app, _, _ = make(tmp_path, observed=False)
    async with client(app) as c:
        response = await c.get("/health", headers=GOOD)
    assert response.status_code == 200 and response.json() == {"status": "ok"}


async def test_health_exposes_the_counters_when_monitoring_is_on_and_they_hold_no_text(tmp_path: Path) -> None:
    app, rag, _ = make(tmp_path, observed=True)
    await rag.ingest([Source(kind="path", uri=str(CORPUS), path=CORPUS, trusted_root=CORPUS)])
    async with client(app) as c:
        await c.post("/query", json={"question": f"bearing temperature {CANARY}"}, headers=GOOD)
        body = (await c.get("/health", headers=GOOD)).json()
    assert body["status"] == "ok"
    stats = body["observability"]
    assert stats["enabled"] is True and stats["capture_content"] is False and stats["spans_started"] >= 5 and stats["spans_dropped"] == 0
    assert {"export_failures", "errors", "redacted_fields", "flush_timeouts", "pending"} <= set(stats)
    assert all(isinstance(v, bool | int) for v in stats.values())
    assert CANARY not in str(body)


async def test_each_http_query_is_one_trace_with_the_request_id_of_the_response(tmp_path: Path) -> None:
    app, rag, backend = make(tmp_path, observed=True)
    await rag.ingest([Source(kind="path", uri=str(CORPUS), path=CORPUS, trusted_root=CORPUS)])
    async with client(app) as c:
        first = (await c.post("/query", json={"question": "bearing temperature"}, headers=GOOD)).json()
        second = (await c.post("/query", json={"question": "pump alarm threshold"}, headers=GOOD)).json()
    roots = [s for s in backend.starts if s["name"] == "rag.query"]
    assert [r["attrs"]["request_id"] for r in roots] == [first["request_id"], second["request_id"]]
    assert CANARY not in backend.everything()


async def test_a_broken_backend_changes_no_http_response(tmp_path: Path) -> None:
    app, rag, backend = make(tmp_path, observed=True)
    backend.fail = {"start", "update", "end"}
    await rag.ingest([Source(kind="path", uri=str(CORPUS), path=CORPUS, trusted_root=CORPUS)])
    async with client(app) as c:
        response = await c.post("/query", json={"question": "bearing temperature"}, headers=GOOD)
        health = await c.get("/health", headers=GOOD)
    assert response.status_code == 200 and response.json()["status"] in {"answered", "insufficient_evidence"}
    assert health.json()["observability"]["errors"] > 0


async def test_the_application_shutdown_closes_the_telemetry_once(tmp_path: Path) -> None:
    app, _, backend = make(tmp_path, observed=True)
    async with app.router.lifespan_context(app):
        assert backend.shutdowns == []
    assert len(backend.shutdowns) == 1
