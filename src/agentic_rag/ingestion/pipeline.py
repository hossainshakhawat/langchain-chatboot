"""Ingestion pipeline (TECH_STACK: Ingestion, Idempotency, Pipeline).

Flow per document: load -> split -> chunk IDs -> skip when every chunk is stored AND no stale chunk remains ->
embed the missing chunks in batches that span documents -> upsert -> delete the document's stale chunks.
Nothing is deleted before the new chunks are stored and IDs are deterministic, so a crashed run converges.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog

from agentic_rag.config.rules import effective_chunking
from agentic_rag.config.schema import AppConfig
from agentic_rag.errors import BudgetExceeded, RagError
from agentic_rag.ingestion.loaders.base import DocumentLoader, LoaderLimits, RawDocument, Source
from agentic_rag.ingestion.loaders.hf_dataset import HuggingFaceDatasetLoader
from agentic_rag.ingestion.registry import LoaderRegistry
from agentic_rag.ingestion.security import (
    check_no_overlap,
    discover_files,
    escaping_link,
    resolve_under_roots,
)
from agentic_rag.ingestion.splitting import split_document
from agentic_rag.runtime import UsageTracker, error_info, guarded_call, run_with_policy
from agentic_rag.store.base import ChunkStore
from agentic_rag.types import Chunk, ChunkingOverrides, DocumentFailure, ErrorInfo, IngestReport

RUN_LEVEL_CODES = frozenset({"EMBEDDING_MISMATCH", "RUN_LIMIT_EXCEEDED", "DATA_DIR_LOCKED", "BUDGET_EXCEEDED"})
log = structlog.get_logger("agentic_rag.ingestion")
Progress = Callable[[dict[str, Any]], None]


@dataclass
class PendingDoc:
    doc_key: str
    source_uri: str
    doc_id: str
    new_ids: set[str]
    chunks: list[Chunk]  # the missing ones, to be embedded and upserted
    vectors: dict[str, list[float]] = field(default_factory=dict)
    failed: bool = False


@dataclass
class _Item:
    source: Source
    file: Path | None = None  # None for a Hugging Face source
    size: int = 0


class IngestionPipeline:
    def __init__(
        self,
        cfg: AppConfig,
        registry: LoaderRegistry,
        store: ChunkStore,
        embeddings: Any,
        usage: UsageTracker,
        *,
        load_dataset_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.registry = registry
        self.store = store
        self.embeddings = embeddings
        self.usage = usage
        self.load_dataset_fn = load_dataset_fn
        self.limits = LoaderLimits(
            max_file_bytes=cfg.ingest.max_file_bytes,
            max_text_chars_per_document=cfg.ingest.max_text_chars_per_document,
            max_pages=cfg.ingest.loaders.pdf.max_pages,
            timeout_s=cfg.ingest.loader_timeout_s,
        )

    # ------------------------------------------------------------------ public

    async def ingest(
        self,
        sources: Sequence[Source],
        *,
        run_chunking: ChunkingOverrides | None = None,
        reset: bool = False,
        on_progress: Progress | None = None,
    ) -> IngestReport:
        run = _Run(self, effective_chunking(self.cfg, run_chunking), on_progress)
        # Validate everything that can be rejected BEFORE a destructive reset: one typo must not wipe the index.
        items, discovery_failures = self._expand(sources)
        self._check_run_limits(items)
        if reset:
            await asyncio.to_thread(self.store.reset)
        report = run.report
        for failure in discovery_failures:
            report.documents_seen += 1
            run.record_failure(failure.details.get("path", "unknown"), None, error_info(failure))
        for item in items:
            await run.process(item)
        await run.finish()
        log.info(
            "ingest_finished",
            seen=report.documents_seen,
            ingested=report.documents_ingested,
            skipped=report.documents_skipped,
            upserted=report.chunks_upserted,
            deleted=report.chunks_deleted,
            failures=len(report.failures),
        )
        return report

    # ------------------------------------------------------------------ source expansion

    def _expand(self, sources: Sequence[Source]) -> tuple[list[_Item], list[RagError]]:
        items: list[_Item] = []
        failures: list[RagError] = []
        data_dir = self.cfg.app.data_dir
        for source in sources:
            if source.kind == "huggingface":
                # Same checks the loader makes (id and options), but before any reset; Hub-side failures cannot be.
                HuggingFaceDatasetLoader(self.cfg.ingest.loaders.huggingface).validate_source(source)
                items.append(_Item(source))
                continue
            if source.path is None:
                raise RagError("INVALID_REQUEST", "A path source needs a path.")
            if source.loader and self.registry.get(source.loader) is None:  # per-file resolution would be too late
                raise RagError(
                    "INVALID_REQUEST",
                    f"Unknown loader {source.loader!r}. Available: {', '.join(self.registry.names())}.",
                    {"field": "loader", "available": self.registry.names()},
                )
            if source.trusted_root is None:
                resolved = resolve_under_roots(source.path, self.cfg.ingest.allowed_roots)
                trusted = next(
                    root.resolve() for root in self.cfg.ingest.allowed_roots if _under(resolved, root.resolve())
                )
            else:
                trusted = source.trusted_root.resolve()
                escape = escaping_link(source.path, trusted)
                if escape is not None:  # a per-document failure, like the same link met inside a directory
                    check_no_overlap(Path(source.path).resolve(), data_dir)  # still a rejected input, before any reset
                    failures.append(escape)
                    continue
                resolved = resolve_under_roots(source.path, [trusted])
            check_no_overlap(resolved, data_dir)
            files, problems = discover_files(resolved, self.cfg.ingest, trusted_root=trusted)
            failures.extend(problems)
            items.extend(_Item(source, file, _size(file)) for file in files)
        return items, failures

    def _check_run_limits(self, items: list[_Item]) -> None:
        ingest = self.cfg.ingest
        files = [i for i in items if i.file is not None]
        if len(files) > ingest.max_files_per_run:
            raise RagError(
                "RUN_LIMIT_EXCEEDED",
                f"{len(files)} files exceed max_files_per_run ({ingest.max_files_per_run}).",
                {"limit": "max_files_per_run", "value": ingest.max_files_per_run},
            )
        total = sum(i.size for i in files)
        if total > ingest.max_total_bytes_per_run:
            raise RagError(
                "RUN_LIMIT_EXCEEDED",
                f"{total} bytes exceed max_total_bytes_per_run ({ingest.max_total_bytes_per_run}).",
                {"limit": "max_total_bytes_per_run", "value": ingest.max_total_bytes_per_run},
            )


def _under(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


class _Run:
    """State of one ingest run."""

    def __init__(self, pipeline: IngestionPipeline, chunking: Any, on_progress: Progress | None) -> None:
        self.p = pipeline
        self.chunking = chunking
        self.on_progress = on_progress
        self.report = IngestReport()
        self.pool: list[tuple[PendingDoc, Chunk]] = []
        self.pending: set[int] = set()  # id() of docs still waiting for vectors
        self.seen_keys: set[str] = set()  # doc_keys already taken in this run
        self.embedded_chars = 0
        self.ingested_at = datetime.now(UTC).isoformat(timespec="seconds")

    # ------------------------------------------------------------ reporting

    def emit(self, event: str, **data: Any) -> None:
        if self.on_progress:
            self.on_progress({"event": event, **data})

    def record_failure(self, source_uri: str, doc_key: str | None, error: ErrorInfo) -> None:
        self.report.failures.append(DocumentFailure(source_uri=source_uri, doc_key=doc_key, error=error))
        log.warning("document_failed", source_uri=source_uri, error_code=error.code)
        self.emit("document_failed", source_uri=source_uri, code=error.code)

    def handle(self, exc: BaseException, source_uri: str, doc_key: str | None) -> None:
        """Run-level errors always propagate; per-document errors are collected when ``continue_on_error``."""
        if isinstance(exc, BudgetExceeded) or (isinstance(exc, RagError) and exc.code in RUN_LEVEL_CODES):
            raise exc
        if not self.p.cfg.ingest.continue_on_error:
            if isinstance(exc, RagError):
                raise exc
            info = error_info(exc)
            raise RagError(info.code, info.message, info.details) from None
        self.record_failure(source_uri, doc_key, error_info(exc))

    # ------------------------------------------------------------ one item (file or HF source)

    async def process(self, item: _Item) -> None:
        source = item.source
        if item.file is None:
            await self._process_hf(source)
            return
        path = item.file
        uri = path.as_uri()
        self.report.documents_seen += 1
        try:
            if item.size > self.p.cfg.ingest.max_file_bytes:
                raise RagError(
                    "FILE_TOO_LARGE",
                    f"{path.name} is {item.size} bytes; the limit is {self.p.cfg.ingest.max_file_bytes}.",
                    {"size": item.size, "max_file_bytes": self.p.cfg.ingest.max_file_bytes},
                )
            loader = await asyncio.to_thread(self.p.registry.resolve, path, source.loader)
            file_source = Source(
                kind="path", uri=uri, path=path, loader=source.loader, trusted_root=source.trusted_root
            )
            await self._documents(loader, file_source, uri)
        except Exception as exc:  # noqa: BLE001 - classified by handle()
            self.handle(exc, uri, uri)

    async def _process_hf(self, source: Source) -> None:
        loader = HuggingFaceDatasetLoader(self.p.cfg.ingest.loaders.huggingface, load_dataset_fn=self.p.load_dataset_fn)
        uri = f"hf://{source.uri}"
        try:
            await self._documents(loader, source, uri, count_each=True)
        except Exception as exc:  # noqa: BLE001
            self.handle(exc, uri, None)

    async def _documents(self, loader: DocumentLoader, source: Source, uri: str, *, count_each: bool = False) -> None:
        async for doc in self._iterate(loader, source):
            if count_each:
                self.report.documents_seen += 1
            try:
                if doc.doc_key in self.seen_keys:  # same doc_id would let this row's cleanup delete the first one's
                    raise RagError(
                        "DUPLICATE_DOCUMENT_KEY",
                        "Another document in this run has the same key; the first one was kept.",
                        {"doc_key": doc.doc_key},
                    )
                self.seen_keys.add(doc.doc_key)
                await self._handle_document(doc, loader.name, source.kind)
            except Exception as exc:  # noqa: BLE001
                self.handle(exc, doc.doc_key, doc.doc_key)

    async def _iterate(self, loader: DocumentLoader, source: Source) -> AsyncIterator[RawDocument]:
        generator: Iterator[RawDocument] = loader.load(source, self.p.limits)
        sentinel = object()
        try:
            while True:
                try:
                    item = await asyncio.wait_for(asyncio.to_thread(next, generator, sentinel), self.p.limits.timeout_s)
                except TimeoutError:
                    raise RagError(
                        "LOADER_TIMEOUT",
                        f"The {loader.name} loader did not finish within {self.p.limits.timeout_s:g} s.",
                        {"loader_timeout_s": self.p.limits.timeout_s},
                    ) from None
                if item is sentinel:
                    return
                yield item  # type: ignore[misc]
        finally:
            try:
                generator.close()  # type: ignore[attr-defined]
            except (ValueError, RuntimeError):  # a timed-out parser thread may still be inside the generator
                pass

    # ------------------------------------------------------------ one document

    async def _handle_document(self, doc: RawDocument, loader_name: str, source_kind: str) -> None:
        chunks = split_document(
            doc,
            chunking=self.chunking,
            source_uri=doc.doc_key,
            source_kind=source_kind,
            loader=loader_name,
            ingested_at=self.ingested_at,
            max_chunks=self.p.cfg.ingest.max_chunks_per_document,
        )
        if not chunks:
            raise RagError("EMPTY_DOCUMENT", f"{doc.title} produced no text chunks.")
        doc_id = chunks[0].doc_id
        new_ids = {c.chunk_id for c in chunks}
        existing = await asyncio.to_thread(self.p.store.existing_ids, [c.chunk_id for c in chunks])
        missing = [c for c in chunks if c.chunk_id not in existing]
        if not missing:
            stale = await asyncio.to_thread(self.p.store.ids_for_doc, doc_id) - new_ids
            if not stale:
                self.report.documents_skipped += 1
                log.info("document_skipped", doc_id=doc_id)
                self.emit("document_skipped", doc_key=doc.doc_key)
                return
            await asyncio.to_thread(self.p.store.delete, sorted(stale))
            self.report.chunks_deleted += len(stale)
            self.report.documents_ingested += 1
            self.emit("document_ingested", doc_key=doc.doc_key)
            return
        pending = PendingDoc(doc.doc_key, doc.doc_key, doc_id, new_ids, missing)
        self.pending.add(id(pending))
        self.pool.extend((pending, chunk) for chunk in missing)
        await self._flush(final=False)

    # ------------------------------------------------------------ embedding

    async def _flush(self, *, final: bool) -> None:
        cfg = self.p.cfg.ingest
        batch, parallel = cfg.embed_batch_size, cfg.embed_concurrency
        while self.pool and (len(self.pool) >= batch * parallel or final):
            window, self.pool = self.pool[: batch * parallel], self.pool[batch * parallel :]
            window = [(d, c) for d, c in window if not d.failed]
            batches = [window[i : i + batch] for i in range(0, len(window), batch)]
            await asyncio.gather(*(self._embed_batch(b) for b in batches))
            await self._complete_ready(window)

    async def _embed_batch(self, batch: list[tuple[PendingDoc, Chunk]]) -> None:
        if not batch:
            return
        texts = [c.text for _, c in batch]
        chars = sum(len(t) for t in texts)
        limit = self.p.cfg.ingest.max_embedding_chars_per_run
        if self.embedded_chars + chars > limit:
            raise RagError(
                "RUN_LIMIT_EXCEEDED",
                f"Embedding this batch would exceed max_embedding_chars_per_run ({limit}).",
                {"limit": "max_embedding_chars_per_run", "value": limit},
            )
        self.embedded_chars += chars
        cfg = self.p.cfg

        async def attempt() -> list[list[float]]:
            return await guarded_call(
                self.p.usage,
                None,
                "embed",
                lambda: self.p.embeddings.aembed_documents(texts),
                timeout_s=cfg.models.embeddings.timeout_s,
                est_tokens=chars // 4,
                model=cfg.models.embeddings.model,
                provider=cfg.models.embeddings.provider,
            )

        outcome = await run_with_policy(
            attempt,
            max_attempts=cfg.agents.agent_max_attempts,
            initial_backoff_s=cfg.agents.retry_initial_backoff_s,
            max_backoff_s=cfg.agents.retry_max_backoff_s,
            jitter=cfg.agents.retry_jitter,
        )
        vectors = outcome.value
        error = outcome.error
        if outcome.status == "ok" and (vectors is None or len(vectors) != len(batch)):
            error = ErrorInfo(code="INTERNAL", message="The embedding model returned the wrong number of vectors.")
        if error is not None or vectors is None:
            for doc in {id(d): d for d, _ in batch}.values():
                if not doc.failed:
                    doc.failed = True
                    self.pending.discard(id(doc))
                    if not cfg.ingest.continue_on_error:
                        raise RagError(error.code, error.message, error.details) if error else RagError("INTERNAL")
                    self.record_failure(doc.source_uri, doc.doc_key, error or ErrorInfo(code="INTERNAL", message=""))
            return
        for (doc, chunk), vector in zip(batch, vectors, strict=True):
            doc.vectors[chunk.chunk_id] = [float(x) for x in vector]

    async def _complete_ready(self, window: list[tuple[PendingDoc, Chunk]]) -> None:
        for doc in {id(d): d for d, _ in window}.values():
            if doc.failed or id(doc) not in self.pending or len(doc.vectors) < len(doc.chunks):
                continue
            self.pending.discard(id(doc))
            try:
                await asyncio.to_thread(
                    self.p.store.upsert, doc.chunks, [doc.vectors[c.chunk_id] for c in doc.chunks]
                )
                self.report.chunks_upserted += len(doc.chunks)
                stale = await asyncio.to_thread(self.p.store.ids_for_doc, doc.doc_id) - doc.new_ids
                if stale:
                    await asyncio.to_thread(self.p.store.delete, sorted(stale))
                    self.report.chunks_deleted += len(stale)
                self.report.documents_ingested += 1
                log.info("document_ingested", doc_id=doc.doc_id, chunks=len(doc.chunks))
                self.emit("document_ingested", doc_key=doc.doc_key)
            except Exception as exc:  # noqa: BLE001
                self.handle(exc, doc.source_uri, doc.doc_key)

    async def finish(self) -> None:
        await self._flush(final=True)


__all__ = ["IngestionPipeline"]
