"""M1.8: RagApp.build and ingest (the facade the CLI and API wrap)."""

from __future__ import annotations

import stat
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.app import RagApp
from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import Source
from agentic_rag.store.chroma import ChromaChunkStore
from agentic_rag.types import ChunkingOverrides
from tests.fakes import CountingEmbeddings, InMemoryStore, make_config

CORPUS = Path(__file__).resolve().parents[1] / "fixtures" / "corpus"


def cfg_for(tmp_path: Path, **overrides: Any) -> Any:
    return make_config(app={"data_dir": str(tmp_path / "data")}, ingest={"allowed_roots": [str(tmp_path / "inbox")]}, **overrides)


def test_build_creates_data_dir_with_mode_0700(tmp_path: Path) -> None:
    RagApp.build(cfg_for(tmp_path), embeddings=CountingEmbeddings())
    assert stat.S_IMODE((tmp_path / "data").stat().st_mode) == 0o700


def test_build_still_validates_the_config_for_injected_objects(tmp_path: Path) -> None:
    remote = cfg_for(tmp_path, models={"chat": {"provider": "openai", "model": "gpt"}})
    with pytest.raises(RagError) as info:
        RagApp.build(remote, embeddings=CountingEmbeddings(), store=InMemoryStore())
    assert info.value.code == "PRIVACY_VIOLATION"
    bad_overlap = make_config(app={"data_dir": str(tmp_path)}, ingest={"allowed_roots": [str(tmp_path / "x")]})
    with pytest.raises(RagError) as info2:
        RagApp.build(bad_overlap, embeddings=CountingEmbeddings(), store=InMemoryStore())
    assert info2.value.code == "CONFIG_INVALID"


def test_build_uses_real_chroma_by_default_and_records_the_embedding_model(tmp_path: Path) -> None:
    app = RagApp.build(cfg_for(tmp_path), embeddings=CountingEmbeddings())
    assert isinstance(app.store, ChromaChunkStore)
    assert app.store._collection.metadata["embedding_model"] == "embed-model"


async def test_ingest_with_injected_fakes_and_chunk_overrides(tmp_path: Path) -> None:
    embeddings, store = CountingEmbeddings(), InMemoryStore()
    app = RagApp.build(cfg_for(tmp_path), embeddings=embeddings, store=store)
    source = Source(kind="path", uri=str(CORPUS), path=CORPUS, trusted_root=CORPUS)
    report = await app.ingest([source], chunking=ChunkingOverrides(chunk_size=300, chunk_overlap=30))
    assert report.documents_ingested == 3 and store.count() == report.chunks_upserted
    assert max(len(c.text) for c, _ in store.rows.values()) <= 300
    assert app.usage.snapshot().llm_calls == len(embeddings.document_calls) >= 1


async def test_ingest_without_sources_uses_allowed_roots(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "a.txt").write_text("a document in the default inbox with well over fifty characters of text.")
    store = InMemoryStore()
    app = RagApp.build(cfg_for(tmp_path), embeddings=CountingEmbeddings(), store=store)
    report = await app.ingest([])
    assert report.documents_ingested == 1 and store.count() == 1


async def test_ingest_rejects_untrusted_paths_outside_allowed_roots(tmp_path: Path) -> None:
    (tmp_path / "inbox").mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "a.txt").write_text("text that is long enough to be a chunk of its own in this fixture.")
    app = RagApp.build(cfg_for(tmp_path), embeddings=CountingEmbeddings(), store=InMemoryStore())
    with pytest.raises(RagError) as info:
        await app.ingest([Source(kind="path", uri="x", path=elsewhere)])
    assert info.value.code == "PATH_NOT_ALLOWED"


async def test_injected_embeddings_are_trusted_and_bypass_check_endpoint(tmp_path: Path) -> None:
    app = RagApp.build(cfg_for(tmp_path), embeddings=CountingEmbeddings(), store=InMemoryStore())
    assert isinstance(app.embeddings, CountingEmbeddings)


async def test_reset_with_a_new_embedding_model_rebuilds_the_index(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "a.txt").write_text("a document in the default inbox with well over fifty characters of text.")
    first = RagApp.build(cfg_for(tmp_path), embeddings=CountingEmbeddings())
    await first.ingest([])
    other = cfg_for(tmp_path, models={"embeddings": {"provider": "ollama", "model": "different-model"}})
    with pytest.raises(RagError) as info:
        RagApp.build(other, embeddings=CountingEmbeddings())
    assert info.value.code == "EMBEDDING_MISMATCH"
    rebuilt = RagApp.build(other, embeddings=CountingEmbeddings(dim=32), allow_mismatch=True)
    report = await rebuilt.ingest([], reset=True)
    assert report.documents_ingested == 1 and rebuilt.store.count() == 1
    assert RagApp.build(other, embeddings=CountingEmbeddings(dim=32)).store.count() == 1
