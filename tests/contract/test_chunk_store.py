"""M1.7: ChunkStore contract suite, run against every backend (row F17), plus Chroma-specific behaviour."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
import pytest
from chromadb.config import Settings

from agentic_rag.errors import RagError
from agentic_rag.store.base import ChunkStore, score_from_distance
from agentic_rag.store.chroma import ChromaChunkStore
from agentic_rag.types import Chunk
from tests.fakes import InMemoryStore


def chunk(cid: str, text: str = "t", doc: str = "d1", **meta: Any) -> Chunk:
    return Chunk(chunk_id=cid, doc_id=doc, text=text, metadata={"doc_id": doc, "chunk_id": cid, **meta})


@pytest.fixture(params=["memory", "chroma"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> ChunkStore:
    if request.param == "memory":
        return InMemoryStore()
    return ChromaChunkStore(tmp_path / "chroma", "contract", embedding_model="embed-model")


# ---------------------------------------------------------------- contract (all backends)


def test_is_a_chunk_store(store: ChunkStore) -> None:
    assert isinstance(store, ChunkStore)
    assert store.space() == "cosine"
    assert store.count() == 0


def test_upsert_is_idempotent_and_overwrites_by_id(store: ChunkStore) -> None:
    store.upsert([chunk("a", "old", kind="x")], [[1.0, 0.0, 0.0]])
    store.upsert([chunk("a", "new", kind="y")], [[1.0, 0.0, 0.0]])
    assert store.count() == 1
    (hit,) = run_search(store, [1.0, 0.0, 0.0], 5)
    assert hit.text == "new" and hit.metadata["kind"] == "y"


def run_search(store: ChunkStore, vector: list[float], k: int, filter: dict[str, Any] | None = None):  # type: ignore[no-untyped-def]
    import asyncio

    return asyncio.run(store.search(vector, k=k, filter=filter))


async def test_search_orders_by_cosine_and_scores_are_clamped(store: ChunkStore) -> None:
    store.upsert(
        [chunk("same"), chunk("near"), chunk("ortho"), chunk("opposite")],
        [[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [-1, 0, 0]],
    )
    hits = await store.search([1.0, 0.0, 0.0], k=4)
    assert [h.chunk_id for h in hits] == ["same", "near", "ortho", "opposite"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert 0.9 < hits[1].score < 1.0
    assert hits[2].score == pytest.approx(0.0, abs=1e-5)
    assert hits[3].score == 0.0  # distance 2 would be -1: clamped
    assert all(0.0 <= h.score <= 1.0 for h in hits)


async def test_search_k_limits_results_and_empty_store_returns_nothing(store: ChunkStore) -> None:
    assert await store.search([1.0, 0.0, 0.0], k=3) == []
    store.upsert([chunk(str(i)) for i in range(6)], [[1, i / 10, 0] for i in range(6)])
    assert len(await store.search([1.0, 0.0, 0.0], k=3)) == 3
    assert len(await store.search([1.0, 0.0, 0.0], k=50)) == 6


async def test_empty_one_key_and_two_key_filters(store: ChunkStore) -> None:
    store.upsert(
        [chunk("a", loader="pdf", source_kind="path"), chunk("b", loader="text", source_kind="path"),
         chunk("c", loader="pdf", source_kind="huggingface")],
        [[1, 0, 0], [0.9, 0.1, 0], [0.8, 0.2, 0]],
    )  # fmt: skip
    ids = lambda hits: {h.chunk_id for h in hits}  # noqa: E731
    assert ids(await store.search([1, 0, 0], k=9, filter={})) == {"a", "b", "c"}
    assert ids(await store.search([1, 0, 0], k=9, filter=None)) == {"a", "b", "c"}
    assert ids(await store.search([1, 0, 0], k=9, filter={"loader": "pdf"})) == {"a", "c"}
    assert ids(await store.search([1, 0, 0], k=9, filter={"loader": "pdf", "source_kind": "path"})) == {"a"}
    assert await store.search([1, 0, 0], k=9, filter={"loader": "nothing"}) == []


def test_delete_existing_ids_and_ids_for_doc(store: ChunkStore) -> None:
    store.upsert([chunk("a", doc="d1"), chunk("b", doc="d1"), chunk("c", doc="d2")], [[1, 0, 0]] * 3)
    assert store.existing_ids(["a", "c", "zzz"]) == {"a", "c"}
    assert store.existing_ids([]) == set()
    assert store.ids_for_doc("d1") == {"a", "b"} and store.ids_for_doc("nope") == set()
    store.delete(["a", "unknown"])
    assert store.ids_for_doc("d1") == {"b"} and store.count() == 2
    store.delete([])


def test_reset_drops_everything_and_stays_usable(store: ChunkStore) -> None:
    store.upsert([chunk("a")], [[1, 0, 0]])
    store.reset()
    assert store.count() == 0 and store.space() == "cosine"
    store.upsert([chunk("b")], [[0, 1, 0]])
    assert store.existing_ids(["a", "b"]) == {"b"}


def test_score_from_distance_clamps() -> None:
    assert score_from_distance(0.0) == 1.0 and score_from_distance(1.0) == 0.0
    assert score_from_distance(2.0) == 0.0 and score_from_distance(-0.5) == 1.0
    assert score_from_distance(0.25) == pytest.approx(0.75)


# ---------------------------------------------------------------- Chroma specifics (real chromadb)


def make_chroma(tmp_path: Path, **kw: Any) -> ChromaChunkStore:
    return ChromaChunkStore(tmp_path / "chroma", "specifics", embedding_model=kw.pop("embedding_model", "embed-model"), **kw)


def test_upsert_larger_than_the_batch_limit_is_sliced(tmp_path: Path) -> None:
    store = make_chroma(tmp_path, max_batch=50)
    chunks = [chunk(f"c{i:03d}", doc=f"d{i % 3}") for i in range(120)]
    calls: list[int] = []
    real_upsert = store._collection.upsert

    def spy(**kwargs: Any) -> Any:
        calls.append(len(kwargs["ids"]))
        return real_upsert(**kwargs)

    store._collection.upsert = spy  # type: ignore[method-assign]
    store.upsert(chunks, [[1.0, i / 120, 0.0] for i in range(120)])
    assert calls == [50, 50, 20] and store.count() == 120
    store.delete([c.chunk_id for c in chunks])
    assert store.count() == 0


def test_real_batch_limit_5500_chunks_in_one_call(tmp_path: Path) -> None:
    """The real limit is 5461 ids per call; 5,500 would raise InternalError without slicing."""
    store = make_chroma(tmp_path)
    n = 5500
    store.upsert([chunk(f"c{i:05d}") for i in range(n)], [[1.0, (i % 97) / 97, 0.5] for i in range(n)])
    assert store.count() == n
    assert len(store.existing_ids([f"c{i:05d}" for i in range(n)])) == n
    store.delete([f"c{i:05d}" for i in range(n)])
    assert store.count() == 0


def test_store_never_calls_an_embedding_function(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    def explode(*a: Any, **k: Any) -> Any:
        raise AssertionError("Chroma's default embedding function must never run")

    monkeypatch.setattr(DefaultEmbeddingFunction, "__call__", explode)
    store = make_chroma(tmp_path)
    store.upsert([chunk("a")], [[1.0, 0.0, 0.0]])
    assert store.count() == 1 and run_search(store, [1.0, 0.0, 0.0], 1)[0].chunk_id == "a"


def test_chroma_client_telemetry_disabled(tmp_path: Path) -> None:
    store = make_chroma(tmp_path)
    assert store._client.get_settings().anonymized_telemetry is False


def test_persists_across_reopen(tmp_path: Path) -> None:
    make_chroma(tmp_path).upsert([chunk("a", "kept")], [[1.0, 0.0, 0.0]])
    reopened = make_chroma(tmp_path)
    assert reopened.count() == 1 and run_search(reopened, [1.0, 0.0, 0.0], 1)[0].text == "kept"


def test_embedding_mismatch_blocks_run(tmp_path: Path) -> None:
    make_chroma(tmp_path).upsert([chunk("a")], [[1.0, 0.0, 0.0]])
    with pytest.raises(RagError) as info:
        make_chroma(tmp_path, embedding_model="another-model")
    assert info.value.code == "EMBEDDING_MISMATCH"
    assert make_chroma(tmp_path).count() == 1  # nothing was written or dropped


def test_vector_dimension_mismatch_writes_nothing(tmp_path: Path) -> None:
    store = make_chroma(tmp_path)
    store.upsert([chunk("a")], [[1.0, 0.0, 0.0]])
    with pytest.raises(RagError) as info:
        store.upsert([chunk("b")], [[1.0, 0.0]])
    assert info.value.code == "EMBEDDING_MISMATCH"
    assert store.count() == 1
    assert make_chroma(tmp_path).count() == 1


def test_distance_space_mismatch_detected(tmp_path: Path) -> None:
    """Chroma silently ignores a different space on reopen, so the adapter reads it back and compares."""
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"), settings=Settings(anonymized_telemetry=False))
    client.create_collection(
        "specifics", configuration={"hnsw": {"space": "l2"}}, metadata={"embedding_model": "embed-model"}, embedding_function=None
    )
    del client
    with pytest.raises(RagError) as info:
        make_chroma(tmp_path)
    assert info.value.code == "EMBEDDING_MISMATCH" and info.value.details["space"] == "l2"


def test_verify_false_allows_reset_with_a_new_model(tmp_path: Path) -> None:
    make_chroma(tmp_path).upsert([chunk("a")], [[1.0, 0.0, 0.0]])
    store = make_chroma(tmp_path, embedding_model="another-model", verify=False)
    store.reset()
    store.upsert([chunk("b")], [[1.0, 0.0]])  # a new model may have another dimension
    assert store.count() == 1
    assert make_chroma(tmp_path, embedding_model="another-model").count() == 1


@pytest.mark.parametrize("name", ["a", "-bad", "bad-", "has space", "x" * 600])
def test_collection_name_rule_is_enforced(tmp_path: Path, name: str) -> None:
    with pytest.raises(RagError) as info:
        ChromaChunkStore(tmp_path / "c", name, embedding_model="m")
    assert info.value.code == "CONFIG_INVALID"


def test_metadata_with_only_scalars_roundtrips(tmp_path: Path) -> None:
    store = make_chroma(tmp_path)
    store.upsert([chunk("a", page=3, ratio=0.5, flag=True, title="T")], [[1.0, 0.0, 0.0]])
    (hit,) = run_search(store, [1.0, 0.0, 0.0], 1)
    assert hit.metadata["page"] == 3 and hit.metadata["flag"] is True and hit.metadata["ratio"] == 0.5
    assert hit.doc_id == "d1"
