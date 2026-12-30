"""Live tier (never runs in CI, skipped without its environment). These need a REAL local model server or the Hub.

    RAG_LIVE_CONFIG=/path/to/config.yaml uv run pytest -m live tests/live/test_local_stack.py   # model server
    RAG_LIVE_HF=1 uv run pytest -m live tests/live/test_local_stack.py -k hf                    # public dataset
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
import pytest

from agentic_rag.app import RagApp
from agentic_rag.config import load_config
from agentic_rag.ingestion.loaders.base import Source
from tests.fakes import CountingEmbeddings, InMemoryStore, make_config

pytestmark = pytest.mark.live
CORPUS = Path(__file__).resolve().parents[1] / "fixtures" / "corpus"


@pytest.mark.skipif(not os.environ.get("RAG_LIVE_CONFIG"), reason="needs RAG_LIVE_CONFIG pointing at a local stack")
async def test_local_stack_smoke(tmp_path: Path) -> None:
    """Ingest the fixture corpus, query, record per-step latencies (calibrates A9), check cloud models are refused."""
    cfg = load_config(Path(os.environ["RAG_LIVE_CONFIG"]), overrides={"app": {"data_dir": str(tmp_path / "data")}})
    app = RagApp.build(cfg)
    timings: dict[str, float] = {}
    started = time.monotonic()
    report = await app.ingest([Source(kind="path", uri=str(CORPUS), path=CORPUS, trusted_root=CORPUS)])
    timings["ingest_s"] = time.monotonic() - started
    assert report.failures == [] and report.documents_ingested == 3
    started = time.monotonic()
    result = await app.query("What temperature must the main bearing stay below?", include_trace=True)
    timings["query_s"] = time.monotonic() - started
    assert result.status in {"answered", "extractive_fallback"} and result.citations
    assert all(c.chunk_id in app.store.existing_ids([c.chunk_id]) for c in result.citations)
    timings.update({f"agent_{t.task_id}_ms": t.latency_ms for t in result.trace or []})
    (tmp_path / "latencies.json").write_text(json.dumps(timings, indent=2))
    print("A9 calibration:", timings)  # noqa: T201 - the point of the live test is the printed numbers

    # X11: a server that is not run with OLLAMA_NO_CLOUD=1 would accept a cloud tag; ours must refuse it.
    base = cfg.models.chat.base_url or "http://127.0.0.1:11434"
    async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
        reply = await client.post(
            f"{base}/api/chat", json={"model": "gpt-oss:120b-cloud", "messages": [], "stream": False}
        )
    assert reply.status_code >= 400, "the local server accepted a cloud model: set OLLAMA_NO_CLOUD=1"


@pytest.mark.skipif(not os.environ.get("RAG_LIVE_HF"), reason="needs network access to the Hugging Face Hub")
async def test_live_hf_public_dataset_ingest(tmp_path: Path) -> None:
    """One real small public dataset through the real ``datasets`` streaming API (embeddings are fakes)."""
    cfg = make_config(app={"data_dir": str(tmp_path / "data")}, ingest={"allowed_roots": [str(tmp_path / "inbox")]})
    store = InMemoryStore()
    app = RagApp.build(cfg, embeddings=CountingEmbeddings(), store=store)
    source = Source(
        kind="huggingface", uri="rajpurkar/squad", options={"split": "train", "text_fields": ["context"], "max_rows": 20}
    )
    first = await app.ingest([source])
    assert first.failures == [] and first.documents_ingested > 0 and store.count() > 0
    second = await app.ingest([source])
    assert second.documents_ingested == 0 and second.documents_skipped == first.documents_ingested
