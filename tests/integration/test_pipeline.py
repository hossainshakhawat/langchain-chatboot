"""M1.8: ingestion pipeline (rows F8, F18, X3, X5, X9, F17, F19). Real Chroma where it matters, fake embeddings."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from datasets import Dataset

from agentic_rag.errors import BudgetExceeded, RagError
from agentic_rag.ingestion.loaders.base import LoaderLimits, RawDocument, RawPart, Source
from agentic_rag.ingestion.pipeline import IngestionPipeline
from agentic_rag.ingestion.registry import default_registry
from agentic_rag.runtime import UsageTracker
from agentic_rag.store.chroma import ChromaChunkStore
from agentic_rag.types import ChunkingOverrides
from tests.fakes import CountingEmbeddings, FlakyStore, InMemoryStore, make_config

REPO = Path(__file__).resolve().parents[2]
CORPUS = REPO / "tests" / "fixtures" / "corpus"


def cfg_for(tmp_path: Path, **overrides: Any) -> Any:
    ingest = {"allowed_roots": [str(tmp_path / "inbox")], **overrides.pop("ingest", {})}
    return make_config(app={"data_dir": str(tmp_path / "data")}, ingest=ingest, **overrides)


def make_pipeline(cfg: Any, store: Any, embeddings: CountingEmbeddings, **kw: Any) -> IngestionPipeline:
    registry = kw.pop("registry", None) or default_registry(cfg.ingest)
    return IngestionPipeline(cfg, registry, store, embeddings, UsageTracker(10**12), **kw)


def named(path: Path) -> Source:
    root = path if path.is_dir() else path.parent
    return Source(kind="path", uri=str(path), path=path, trusted_root=root)


def write_docs(directory: Path, n: int, prefix: str = "doc") -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        path = directory / f"{prefix}{i:03d}.txt"
        path.write_text(f"{prefix} number {i} describes subject {i} with enough words to pass the minimum size rule.")
        paths.append(path)
    return paths


async def run(pipeline: IngestionPipeline, *sources: Source, **kw: Any):  # type: ignore[no-untyped-def]
    return await pipeline.ingest(list(sources), **kw)


# ---------------------------------------------------------------- fixture corpus, idempotency


async def test_corpus_ingests_and_report_counts_equal_store_counts(tmp_path: Path) -> None:
    cfg = cfg_for(tmp_path)
    store = ChromaChunkStore(tmp_path / "chroma", "default", embedding_model="embed-model")
    pipeline = make_pipeline(cfg, store, CountingEmbeddings())
    report = await run(pipeline, named(CORPUS), run_chunking=ChunkingOverrides(chunk_size=500, chunk_overlap=50))
    assert report.failures == []
    assert report.documents_seen == 3 and report.documents_ingested == 3 and report.documents_skipped == 0
    assert report.chunks_upserted == store.count() > 3
    assert report.chunks_deleted == 0
    sources = {m["source_uri"] for m in store._collection.get(include=["metadatas"])["metadatas"]}
    assert len(sources) == 3 and all(s.startswith("file://") for s in sources)


async def test_ingest_then_reingest_is_noop(tmp_path: Path) -> None:
    cfg = cfg_for(tmp_path)
    store = InMemoryStore()
    embeddings = CountingEmbeddings()
    pipeline = make_pipeline(cfg, store, embeddings)
    chunking = ChunkingOverrides(chunk_size=500, chunk_overlap=50)
    first = await run(pipeline, named(CORPUS), run_chunking=chunking)
    calls, writes, upserts = embeddings.calls, store.chunks_written, store.upsert_calls
    second = await run(pipeline, named(CORPUS), run_chunking=chunking)
    assert (embeddings.calls, store.chunks_written, store.upsert_calls) == (calls, writes, upserts)
    assert second.documents_skipped == first.documents_ingested == 3
    assert second.documents_ingested == 0 and second.chunks_upserted == 0 and second.chunks_deleted == 0


async def test_edits_replace_stale_chunks_without_duplicates(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    (path,) = write_docs(inbox, 1)
    cfg, store = cfg_for(tmp_path), InMemoryStore()
    pipeline = make_pipeline(cfg, store, CountingEmbeddings())
    await run(pipeline, named(inbox))
    old_ids = set(store.rows)
    path.write_text("A completely different body of text that replaces the earlier content of this file entirely.")
    report = await run(pipeline, named(inbox))
    assert report.documents_ingested == 1 and report.chunks_deleted == len(old_ids)
    assert set(store.rows).isdisjoint(old_ids) and store.count() == report.chunks_upserted


async def test_chunk_setting_change_replaces_chunks(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "long.txt").write_text(" ".join(f"sentence{i} about topic {i % 7}." for i in range(200)))
    cfg, store = cfg_for(tmp_path), InMemoryStore()
    pipeline = make_pipeline(cfg, store, CountingEmbeddings())
    await run(pipeline, named(inbox), run_chunking=ChunkingOverrides(chunk_size=400, chunk_overlap=40))
    before = store.count()
    report = await run(pipeline, named(inbox), run_chunking=ChunkingOverrides(chunk_size=800, chunk_overlap=80))
    assert report.chunks_deleted == before and 0 < store.count() < before
    assert len({c.doc_id for c, _ in store.rows.values()}) == 1


async def test_crash_between_upsert_and_stale_delete_converges(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    (path,) = write_docs(inbox, 1)
    cfg, inner = cfg_for(tmp_path), InMemoryStore()
    await run(make_pipeline(cfg, inner, CountingEmbeddings()), named(inbox))
    path.write_text("Version two of the document, long enough to be kept as a chunk by the splitter rules.")
    crashing = make_pipeline(cfg, FlakyStore(inner, fail_on=["delete"]), CountingEmbeddings())
    crashed = await run(crashing, named(inbox))
    assert len(crashed.failures) == 1 and crashed.failures[0].error.code == "INTERNAL"
    assert inner.count() == 2  # old and new chunks coexist after the crash
    healthy = make_pipeline(cfg, inner, embeddings := CountingEmbeddings())
    report = await run(healthy, named(inbox))
    assert embeddings.calls == 0, "every new chunk was already stored: nothing to embed"
    assert report.chunks_deleted == 1 and inner.count() == 1 and report.failures == []


async def test_all_new_chunks_stored_but_stale_present_still_converges(tmp_path: Path) -> None:
    """A document whose chunks are all stored must NOT be skipped while stale chunks of it remain."""
    inbox = tmp_path / "inbox"
    (path,) = write_docs(inbox, 1)
    cfg, store = cfg_for(tmp_path), InMemoryStore()
    pipeline = make_pipeline(cfg, store, CountingEmbeddings())
    await run(pipeline, named(inbox))
    (chunk, vector), = store.rows.values()
    stale = chunk.model_copy(update={"chunk_id": f"{chunk.doc_id}-00009-deadbeef0000"})
    store.upsert([stale], [vector])
    report = await run(pipeline, named(inbox))
    assert store.count() == 1 and report.chunks_deleted == 1 and report.documents_skipped == 0


# ---------------------------------------------------------------- batching, limits, failures


async def test_batches_span_documents(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    write_docs(inbox, 200)
    cfg = cfg_for(tmp_path, ingest={"embed_batch_size": 32})
    embeddings, store = CountingEmbeddings(), InMemoryStore()
    report = await run(make_pipeline(cfg, store, embeddings), named(inbox))
    assert report.documents_ingested == 200 and store.count() == 200
    assert embeddings.document_calls == [32] * 6 + [8]


async def test_file_too_large_rejected_before_read(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "big.txt").write_text("x" * 5000)
    (inbox / "ok.txt").write_text("a small file that has more than fifty characters of plain text in it.")
    cfg = cfg_for(tmp_path, ingest={"max_file_bytes": 1000})
    opened: list[str] = []
    registry = default_registry(cfg.ingest)
    real_resolve = registry.resolve
    registry.resolve = lambda path, explicit=None: (opened.append(path.name), real_resolve(path, explicit))[1]  # type: ignore[method-assign]
    report = await run(make_pipeline(cfg, InMemoryStore(), CountingEmbeddings(), registry=registry), named(inbox))
    assert [f.error.code for f in report.failures] == ["FILE_TOO_LARGE"]
    assert opened == ["ok.txt"], "the oversized file must not even be opened for type detection"
    assert report.documents_ingested == 1


async def test_run_limits_abort_before_embedding(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    write_docs(inbox, 5)
    for limits in ({"max_files_per_run": 3}, {"max_total_bytes_per_run": 100}):
        cfg = cfg_for(tmp_path, ingest=limits)
        embeddings = CountingEmbeddings()
        with pytest.raises(RagError) as info:
            await run(make_pipeline(cfg, InMemoryStore(), embeddings), named(inbox))
        assert info.value.code == "RUN_LIMIT_EXCEEDED" and embeddings.calls == 0


async def test_embedding_char_limit_aborts_before_the_batch_that_would_exceed_it(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    write_docs(inbox, 10)
    cfg = cfg_for(tmp_path, ingest={"max_embedding_chars_per_run": 200, "embed_batch_size": 2})
    embeddings, store = CountingEmbeddings(), InMemoryStore()
    with pytest.raises(RagError) as info:
        await run(make_pipeline(cfg, store, embeddings), named(inbox))
    assert info.value.code == "RUN_LIMIT_EXCEEDED"
    assert sum(len(t) for t in embeddings.texts) <= 200


async def test_continue_on_error_collects_failures_and_keeps_going(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    write_docs(inbox, 2)
    (inbox / "empty.txt").write_bytes(b"")
    (inbox / "weird.xyz").write_text("unknown format")
    cfg = cfg_for(tmp_path)
    report = await run(make_pipeline(cfg, InMemoryStore(), CountingEmbeddings()), named(inbox))
    assert report.documents_ingested == 2
    codes = {f.error.code for f in report.failures}
    assert codes == {"EMPTY_DOCUMENT", "UNSUPPORTED_FORMAT"}
    assert all(f.source_uri.startswith("file://") for f in report.failures)


async def test_continue_on_error_false_stops_at_the_first_failure(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    write_docs(inbox, 2)
    (inbox / "a_empty.txt").write_bytes(b"")
    cfg = cfg_for(tmp_path, ingest={"continue_on_error": False})
    with pytest.raises(RagError) as info:
        await run(make_pipeline(cfg, InMemoryStore(), CountingEmbeddings()), named(inbox))
    assert info.value.code == "EMPTY_DOCUMENT"


async def test_too_many_chunks_fails_only_that_document(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "big.txt").write_text("word " * 3000)
    (inbox / "small.txt").write_text("a small document that has well over fifty characters in its body text.")
    cfg = cfg_for(tmp_path, ingest={"max_chunks_per_document": 5})
    report = await run(make_pipeline(cfg, InMemoryStore(), CountingEmbeddings()), named(inbox))
    assert [f.error.code for f in report.failures] == ["TOO_MANY_CHUNKS"] and report.documents_ingested == 1


async def test_loader_timeout_is_typed_and_the_run_continues(tmp_path: Path) -> None:
    class SlowLoader:
        name = "slow"
        extensions: tuple[str, ...] = (".slow",)

        def sniff(self, head: bytes) -> bool:
            return True

        def load(self, source: Source, limits: LoaderLimits) -> Iterator[RawDocument]:
            time.sleep(0.4)
            yield RawDocument("k", "t", [RawPart("never reached in time " * 5)])

    inbox = tmp_path / "inbox"
    write_docs(inbox, 1)
    (inbox / "x.slow").write_text("zzz")
    cfg = cfg_for(tmp_path, ingest={"loader_timeout_s": 0.05})
    registry = default_registry(cfg.ingest)
    registry.register(SlowLoader())
    report = await run(make_pipeline(cfg, InMemoryStore(), CountingEmbeddings(), registry=registry), named(inbox))
    assert [f.error.code for f in report.failures] == ["LOADER_TIMEOUT"] and report.documents_ingested == 1


async def test_embedding_errors_retry_then_fail_the_batch_documents(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    write_docs(inbox, 2)
    cfg = cfg_for(tmp_path, agents={"agent_max_attempts": 2, "retry_initial_backoff_s": 0.001, "retry_max_backoff_s": 0.001})

    class Busy(Exception):
        status_code = 503

    embeddings = CountingEmbeddings()
    embeddings.fail = [Busy(), Busy()]  # the first batch exhausts both attempts
    store = InMemoryStore()
    report = await run(make_pipeline(cfg, store, embeddings), named(inbox))
    assert report.documents_ingested == 0 and len(report.failures) == 2
    assert {f.error.code for f in report.failures} == {"UPSTREAM_MODEL_ERROR"} and store.count() == 0
    embeddings.fail = [Busy()]  # one transient failure is retried and succeeds
    report = await run(make_pipeline(cfg, store, embeddings), named(inbox))
    assert report.documents_ingested == 2 and report.failures == []


async def test_budget_exceeded_aborts_the_run(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    write_docs(inbox, 3)
    cfg = cfg_for(tmp_path, ingest={"embed_batch_size": 1})
    pipeline = IngestionPipeline(cfg, default_registry(cfg.ingest), InMemoryStore(), CountingEmbeddings(), UsageTracker(1))
    with pytest.raises(BudgetExceeded):
        await pipeline.ingest([named(inbox)])


# ---------------------------------------------------------------- guards: embedding model, paths, reset


async def test_embedding_mismatch_blocks_run(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    write_docs(inbox, 2)
    cfg = cfg_for(tmp_path)
    first = ChromaChunkStore(tmp_path / "chroma", "default", embedding_model="embed-model")
    await run(make_pipeline(cfg, first, CountingEmbeddings(dim=64)), named(inbox))
    wrong_dim = make_pipeline(cfg, first, CountingEmbeddings(dim=32))
    (inbox / "new.txt").write_text("a brand new document with plenty of characters to become a chunk of its own.")
    with pytest.raises(RagError) as info:
        await run(wrong_dim, named(inbox))
    assert info.value.code == "EMBEDDING_MISMATCH" and first.count() == 2


async def test_untrusted_source_must_be_under_allowed_roots(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    write_docs(outside, 1)
    cfg = cfg_for(tmp_path)
    pipeline = make_pipeline(cfg, InMemoryStore(), CountingEmbeddings())
    with pytest.raises(RagError) as info:
        await run(pipeline, Source(kind="path", uri="x", path=outside))
    assert info.value.code == "PATH_NOT_ALLOWED"
    inbox = tmp_path / "inbox"
    write_docs(inbox, 1)
    report = await run(pipeline, Source(kind="path", uri="x", path=inbox))
    assert report.documents_ingested == 1


async def test_named_path_outside_allowed_roots_ingests_but_overlap_with_data_dir_does_not(tmp_path: Path) -> None:
    outside = tmp_path / "somewhere"
    write_docs(outside, 1)
    cfg = cfg_for(tmp_path)
    pipeline = make_pipeline(cfg, InMemoryStore(), CountingEmbeddings())
    assert (await run(pipeline, named(outside))).documents_ingested == 1
    for bad in (tmp_path, tmp_path / "data", tmp_path / "data" / "inner"):
        bad.mkdir(exist_ok=True)
        with pytest.raises(RagError) as info:
            await run(pipeline, named(bad))
        assert info.value.code == "PATH_NOT_ALLOWED"


async def test_missing_path_is_not_found(tmp_path: Path) -> None:
    pipeline = make_pipeline(cfg_for(tmp_path), InMemoryStore(), CountingEmbeddings())
    with pytest.raises(RagError) as info:
        await run(pipeline, named(tmp_path / "ghost"))
    assert info.value.code == "NOT_FOUND"


async def test_reset_with_invalid_input_leaves_the_existing_index_intact(tmp_path: Path) -> None:
    """ARCH R1 M1: everything that can be rejected is rejected before ``store.reset`` runs."""
    inbox = tmp_path / "inbox"
    write_docs(inbox, 2)
    cfg, store = cfg_for(tmp_path), InMemoryStore()
    pipeline = make_pipeline(cfg, store, CountingEmbeddings())
    await run(pipeline, named(inbox))
    before = store.count()
    assert before > 0
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.txt").write_text("text outside every allowed root\n")
    bad_sources = {
        "NOT_FOUND": Source(kind="path", uri="ghost", path=tmp_path / "ghost", trusted_root=tmp_path),
        "PATH_NOT_ALLOWED": Source(kind="path", uri="o", path=outside / "x.txt"),  # untrusted and outside allowed_roots
        "HF_DATASET_INVALID": Source(kind="huggingface", uri="../../etc/passwd"),
        # ARCH R3 M1: an unknown --loader name is a run-level input error, not a per-file failure after the wipe.
        "INVALID_REQUEST": Source(kind="path", uri="i", path=inbox, trusted_root=inbox, loader="nope"),
    }
    for code, source in bad_sources.items():
        with pytest.raises(RagError) as info:
            await run(pipeline, source, reset=True)
        assert info.value.code == code
        assert store.count() == before, code
    # ARCH R2 M1: invalid HF *options* are run-level input errors too (empty text_fields, bad split, max_rows 0).
    for options in (
        {"text_fields": []}, {"text_fields": [""]}, {"text_fields": ["text", "  "]}, {"split": "train[:5]"},
        {"split": "bad split"}, {"max_rows": 0}, {"skip_rows": -1},
    ):  # fmt: skip
        with pytest.raises(RagError) as info:
            await run(pipeline, Source(kind="huggingface", uri="org/name", options=options), reset=True)
        assert info.value.code == "CONFIG_INVALID", options
        assert store.count() == before, options
    tight = make_pipeline(cfg_for(tmp_path, ingest={"max_files_per_run": 1}), store, CountingEmbeddings())
    with pytest.raises(RagError) as info:
        await run(tight, named(inbox), reset=True)
    assert info.value.code == "RUN_LIMIT_EXCEEDED" and store.count() == before


async def test_reset_drops_the_collection_first(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    paths = write_docs(inbox, 2)
    cfg, store = cfg_for(tmp_path), InMemoryStore()
    pipeline = make_pipeline(cfg, store, CountingEmbeddings())
    await run(pipeline, named(inbox))
    paths[1].unlink()
    report = await run(pipeline, named(inbox), reset=True)
    assert store.count() == 1 and report.documents_ingested == 1 and report.documents_skipped == 0


async def test_progress_callback_receives_events(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    write_docs(inbox, 2)
    events: list[dict[str, Any]] = []
    pipeline = make_pipeline(cfg_for(tmp_path), InMemoryStore(), CountingEmbeddings())
    await run(pipeline, named(inbox), on_progress=events.append)
    assert [e["event"] for e in events].count("document_ingested") == 2


# ---------------------------------------------------------------- Hugging Face end to end


def hf_loader_fn(rows: int):  # type: ignore[no-untyped-def]
    data = {"text": [f"row {i} is about unique subject number {i} and carries enough words to be kept" for i in range(rows)]}
    calls: list[dict[str, Any]] = []

    def load(path: str, **kwargs: Any) -> Any:
        calls.append(kwargs)
        ds = Dataset.from_dict(data)
        return ds.to_iterable_dataset() if kwargs["streaming"] else ds

    return load, calls


async def test_hf_200_rows_ingest_twice_second_run_is_noop(tmp_path: Path) -> None:
    fn, _ = hf_loader_fn(300)
    cfg, store, embeddings = cfg_for(tmp_path), InMemoryStore(), CountingEmbeddings()
    pipeline = make_pipeline(cfg, store, embeddings, load_dataset_fn=fn)
    source = Source(kind="huggingface", uri="org/name", options={"max_rows": 200, "revision": "abc"})
    first = await run(pipeline, source)
    assert first.documents_ingested == 200 and store.count() == 200
    calls, writes = embeddings.calls, store.chunks_written
    second = await run(pipeline, source)
    assert (embeddings.calls, store.chunks_written) == (calls, writes)
    assert second.documents_skipped == 200 and second.documents_ingested == 0


async def test_hf_duplicate_id_field_values_fail_the_later_row_and_keep_the_first(tmp_path: Path) -> None:
    """PR2 review 1: two rows sharing an id_field value used to share a doc_id, and the second row's stale-chunk
    cleanup deleted the first row's chunk (seen=2, stored=1, no failure, and every re-run rewrote it)."""
    data = {
        "uid": [1, 1, 2],
        "text": [f"row {i} is about unique subject number {i} and carries enough words to be kept" for i in range(3)],
    }

    def load(path: str, **kwargs: Any) -> Any:
        ds = Dataset.from_dict(data)
        return ds.to_iterable_dataset() if kwargs["streaming"] else ds

    cfg, store, embeddings = cfg_for(tmp_path), InMemoryStore(), CountingEmbeddings()
    pipeline = make_pipeline(cfg, store, embeddings, load_dataset_fn=load)
    source = Source(kind="huggingface", uri="org/name", options={"id_field": "uid", "revision": "abc"})
    first = await run(pipeline, source)
    assert (first.documents_seen, first.documents_ingested) == (3, 2)
    assert [f.error.code for f in first.failures] == ["DUPLICATE_DOCUMENT_KEY"]
    assert first.failures[0].doc_key and first.failures[0].doc_key.endswith("#id=1")
    assert store.count() == 2, "the first row's chunk must survive"
    texts = " ".join(c.text for c, _ in store.rows.values())
    assert "row 0" in texts and "row 1" not in texts and "row 2" in texts  # first one wins, deterministically
    calls, writes = embeddings.calls, store.chunks_written
    second = await run(pipeline, source)
    assert (embeddings.calls, store.chunks_written) == (calls, writes), "a re-run must not rewrite anything"
    assert second.documents_skipped == 2 and len(second.failures) == 1


async def test_langchain_adapter_e2e_ingest(tmp_path: Path) -> None:
    """A fake LangChain ``BaseLoader`` for ``.xyz`` ingests end to end through the registry and pipeline."""
    from agentic_rag.ingestion.loaders.langchain_adapter import LangChainLoaderAdapter
    from tests.plugin_fixtures import FakeXyzBaseLoader

    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "records.xyz").write_text("first record line with enough text to be kept\nsecond record line also long enough\n")
    cfg = cfg_for(tmp_path)
    registry = default_registry(cfg.ingest)
    registry.register(LangChainLoaderAdapter("fakexyz", (".xyz",), lambda path: FakeXyzBaseLoader(path)))
    store = InMemoryStore()
    report = await run(make_pipeline(cfg, store, CountingEmbeddings(), registry=registry), named(inbox))
    assert report.failures == [] and report.documents_ingested == 1 and store.count() >= 1
    assert {c.metadata["loader"] for c, _ in store.rows.values()} == {"fakexyz"}


async def test_hf_failure_is_a_typed_source_failure(tmp_path: Path) -> None:
    def broken(path: str, **kwargs: Any) -> Any:
        raise ConnectionError("no route")

    pipeline = make_pipeline(cfg_for(tmp_path), InMemoryStore(), CountingEmbeddings(), load_dataset_fn=broken)
    report = await run(pipeline, Source(kind="huggingface", uri="org/name"))
    assert [f.error.code for f in report.failures] == ["HF_NETWORK_ERROR"]
    assert report.failures[0].source_uri == "hf://org/name"
