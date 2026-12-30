"""O5: HTTP smoke with the REAL Langfuse SDK and a fake loopback Langfuse server: only metadata arrives."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

pytest.importorskip("langfuse")

from agentic_rag.api import create_app  # noqa: E402
from agentic_rag.app import RagApp  # noqa: E402
from agentic_rag.ingestion.loaders.base import Source  # noqa: E402
from agentic_rag.observability.factory import build_telemetry  # noqa: E402
from tests.fake_langfuse import fake_langfuse  # noqa: E402
from tests.fakes import CountingEmbeddings, InMemoryStore, ScriptedChatModel, make_config  # noqa: E402
from tests.unit.test_langfuse_backend import attrs_of, spans_of  # noqa: E402

CORPUS = Path(__file__).resolve().parents[1] / "fixtures" / "corpus"
CANARY = "CANARYtext-ZZZ-9q"
KEYS = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test-0123456789", "LANGFUSE_SECRET_KEY": "sk-lf-test-fedcba9876"}  # pragma: allowlist secret


@pytest.fixture(autouse=True)
def fresh_sdk() -> Any:
    yield
    from langfuse._client.resource_manager import LangfuseResourceManager

    LangfuseResourceManager.reset()


async def test_http_query_and_shutdown_send_metadata_only_spans_and_the_health_counters_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    with fake_langfuse() as lf:
        config = make_config(
            app={"data_dir": str(tmp_path / "data")},
            dispatcher={"strategy": "passthrough"},
            ingest={"allowed_roots": [str(CORPUS)]},
            observability={"langfuse": {"enabled": True, "host": lf.url, "flush_timeout_s": 5}},
        )
        rag = RagApp.build(
            config,
            embeddings=CountingEmbeddings(),
            store=InMemoryStore(),
            chat_models={
                "dispatcher": ScriptedChatModel(),
                "synthesizer": ScriptedChatModel(script=[f"The limit is 70 degrees {CANARY} [1]."]),
            },
            telemetry=build_telemetry(config, KEYS),
        )
        await rag.ingest([Source(kind="path", uri=str(CORPUS), path=CORPUS, trusted_root=CORPUS)])
        app = create_app(rag, config, env={})
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8080") as c:
                headers = {"Host": "127.0.0.1:8080"}
                answer = await c.post("/query", json={"question": f"bearing limit {CANARY}"}, headers=headers)
                health = (await c.get("/health", headers=headers)).json()
        assert answer.status_code == 200 and CANARY in answer.json()["answer"]
        assert health["observability"]["spans_started"] >= 7 and health["observability"]["spans_dropped"] == 0
        assert lf.wait_for(1)
        assert set(lf.paths()) == {"POST /api/public/otel/v1/traces"}
        assert CANARY.encode() not in lf.body_bytes()
        names = {s.name for s in spans_of(lf)}
        assert {"rag.ingest", "rag.query", "llm.synthesizer"} <= names
        root = next(s for s in spans_of(lf) if s.name == "rag.query")
        assert attrs_of(root)["langfuse.observation.metadata.request_id"] == answer.json()["request_id"]
