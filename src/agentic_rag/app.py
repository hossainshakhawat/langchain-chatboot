"""The Python facade: the single layer the CLI and the HTTP API wrap."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import structlog
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from agentic_rag.config.privacy import enforce_privacy, set_telemetry_env
from agentic_rag.config.rules import validate_runtime
from agentic_rag.config.schema import AppConfig
from agentic_rag.errors import RagError
from agentic_rag.graph.build import GraphDeps, build_graph
from agentic_rag.graph.run import run_query
from agentic_rag.ingestion.loaders.base import Source
from agentic_rag.ingestion.pipeline import IngestionPipeline, Progress
from agentic_rag.ingestion.registry import LoaderRegistry, default_registry
from agentic_rag.ingestion.security import ensure_data_dir
from agentic_rag.llm import build_chat_models, build_embeddings
from agentic_rag.observability import NOOP, Telemetry, use_telemetry
from agentic_rag.observability.factory import build_telemetry
from agentic_rag.runtime import UsageTracker, new_request_id
from agentic_rag.store.base import ChunkStore
from agentic_rag.store.chroma import ChromaChunkStore
from agentic_rag.types import ChunkingOverrides, IngestReport, QueryResult, Scalar

log = structlog.get_logger("agentic_rag.app")
MAX_TOP_K = 100


def _trace_startup_failure(telemetry: Telemetry, error: RagError, *, owned: bool) -> None:
    """One root span with the error code (nothing else), then end the telemetry if this call built it."""
    log.warning("startup_failed", error_code=error.code)
    try:
        with telemetry.span("rag.startup"):
            raise error  # the span records the code and the error level
    except RagError:
        pass
    if owned:
        telemetry.shutdown()


class RagApp:
    """Build with ``RagApp.build``. Injected objects are trusted and bypass ``check_endpoint``."""

    def __init__(
        self,
        cfg: AppConfig,
        store: ChunkStore,
        registry: LoaderRegistry,
        *,
        embeddings: Embeddings | None,
        chat_models: Mapping[str, BaseChatModel] | None,
        load_dataset_fn: Callable[..., Any] | None,
        clock: Callable[[], float] = time.monotonic,
        telemetry: Telemetry = NOOP,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.registry = registry
        self.clock = clock
        self.telemetry = telemetry
        self._embeddings = embeddings
        self._chat_models = dict(chat_models) if chat_models is not None else None
        self.load_dataset_fn = load_dataset_fn
        self.usage = UsageTracker(max_tokens=10**12)  # ingestion is bounded by ingest.max_embedding_chars_per_run

    @classmethod
    def build(
        cls,
        cfg: AppConfig,
        *,
        embeddings: Embeddings | None = None,
        chat_models: Mapping[str, BaseChatModel] | None = None,
        store: ChunkStore | None = None,
        load_dataset_fn: Callable[..., Any] | None = None,
        allow_mismatch: bool = False,
        telemetry: Telemetry | None = None,
    ) -> RagApp:
        enforce_privacy(cfg)  # the config is validated even when objects are injected
        set_telemetry_env(cfg)
        for warning in validate_runtime(cfg):
            log.warning("startup_check", message=warning)
        data_dir = ensure_data_dir(cfg.app.data_dir)
        owned = telemetry is None
        if telemetry is None:
            telemetry = build_telemetry(cfg)  # the shared no-op unless observability.langfuse.enabled
        try:
            if store is None:
                store = ChromaChunkStore(
                    data_dir / "chroma",
                    cfg.vector_store.collection,
                    embedding_model=cfg.models.embeddings.model,
                    verify=not allow_mismatch,
                )
            return cls(
                cfg,
                store,
                default_registry(cfg.ingest),
                embeddings=embeddings,
                chat_models=chat_models,
                load_dataset_fn=load_dataset_fn,
                telemetry=telemetry,
            )
        except RagError as error:
            # Everything above ran before any telemetry existed, so it leaves no trace by design: the privacy guard
            # decides whether a monitoring host may be contacted at all. From here on a refusal (EMBEDDING_MISMATCH,
            # an unusable store) is one root span with its code, and the telemetry this call built is flushed,
            # because the caller never gets an app to close.
            _trace_startup_failure(telemetry, error, owned=owned)
            raise

    def close(self) -> None:
        """Flush and stop monitoring (bounded by ``observability.langfuse.flush_timeout_s``); never raises."""
        self.telemetry.shutdown()

    @property
    def embeddings(self) -> Embeddings:
        if self._embeddings is None:
            self._embeddings = build_embeddings(self.cfg)
        return self._embeddings

    @property
    def chat_models(self) -> Mapping[str, BaseChatModel]:
        if self._chat_models is None:
            self._chat_models = build_chat_models(self.cfg)
        return self._chat_models

    async def ingest(
        self,
        sources: Sequence[Source],
        *,
        chunking: ChunkingOverrides | None = None,
        reset: bool = False,
        on_progress: Progress | None = None,
    ) -> IngestReport:
        if not sources:  # no PATH and no --hf: ingest allowed_roots
            sources = [self._root_source(root) for root in self.cfg.ingest.allowed_roots]
        pipeline = IngestionPipeline(
            self.cfg,
            self.registry,
            self.store,
            self.embeddings,
            self.usage,
            load_dataset_fn=self.load_dataset_fn,
        )
        # One trace per ingest run, counts only: no file names, paths, dataset ids or document text. The run's id is
        # bound to every log line of the run, goes into the report (CLI and HTTP output) and is the trace's id.
        request_id = new_request_id()
        with (
            use_telemetry(self.telemetry),
            structlog.contextvars.bound_contextvars(request_id=request_id),
            self.telemetry.span("rag.ingest", request_id=request_id) as span,
        ):
            log.info("ingest_started", reset=reset)
            report = await pipeline.ingest(sources, run_chunking=chunking, reset=reset, on_progress=on_progress)
            report.request_id = request_id
            span.set(
                documents_seen=report.documents_seen,
                documents_ingested=report.documents_ingested,
                documents_skipped=report.documents_skipped,
                chunks_upserted=report.chunks_upserted,
                chunks_deleted=report.chunks_deleted,
                failures=len(report.failures),
                reset=reset,
                **{f"failures_{code}": n for code, n in Counter(f.error.code for f in report.failures).items()},
            )
            if report.failures:
                span.level("WARNING", "documents_failed")  # a partly failed run (exit code 3) is not a green trace
            return report

    @staticmethod
    def _root_source(root: Any) -> Source:
        if not root.exists():
            raise RagError("NOT_FOUND", f"allowed_roots entry does not exist: {root}", {"path": str(root)})
        return Source(kind="path", uri=str(root), path=root, trusted_root=root.resolve())

    def _validate_query(
        self, question: str, max_agents: int | None, top_k: int | None, filters: Mapping[str, Scalar] | None
    ) -> None:
        limits = self.cfg.limits
        if not question.strip():
            raise RagError("INVALID_REQUEST", "The question is empty.", {"field": "question"})
        if len(question) > limits.max_question_chars:
            raise RagError(
                "INVALID_REQUEST",
                f"The question is longer than {limits.max_question_chars} characters.",
                {"field": "question", "max_question_chars": limits.max_question_chars},
            )
        if top_k is not None and not 1 <= top_k <= MAX_TOP_K:
            raise RagError("INVALID_REQUEST", f"top_k must be between 1 and {MAX_TOP_K}.", {"field": "top_k"})
        if max_agents is not None and max_agents < 1:
            raise RagError("INVALID_REQUEST", "max_agents must be at least 1.", {"field": "max_agents"})
        for key in filters or {}:
            if key not in self.cfg.retrieval.filterable_keys:
                raise RagError(
                    "INVALID_REQUEST",
                    f"Filter key {key!r} is not allowed. Allowed: {', '.join(self.cfg.retrieval.filterable_keys)}.",
                    {"field": "filters", "key": key},
                )

    async def query(
        self,
        question: str,
        *,
        max_agents: int | None = None,
        top_k: int | None = None,
        filters: Mapping[str, Scalar] | None = None,
        model_overrides: Mapping[str, Mapping[str, Any]] | None = None,
        include_trace: bool = False,
    ) -> QueryResult:
        request_id = new_request_id()
        try:
            self._validate_query(question, max_agents, top_k, filters)
            # Overrides are built (and guarded) before anything runs; injected models are trusted as they are.
            chat_models = build_chat_models(self.cfg, model_overrides) if model_overrides else self.chat_models
            deps = GraphDeps(
                cfg=self.cfg,
                store=self.store,
                embeddings=self.embeddings,
                chat_models=chat_models,
                clock=self.clock,
            )
        except RagError as error:
            # A request that never reached the graph still leaves one root span: the id, the question length and the
            # error code, nothing else (no question text, no message).
            log.warning("query_rejected", request_id=request_id, error_code=error.code)
            with self.telemetry.span("rag.query", request_id=request_id, question_chars=len(question)):
                raise
        with use_telemetry(self.telemetry):
            return await run_query(
                build_graph(deps),
                deps,
                question,
                request_id=request_id,
                filters=dict(filters) if filters else None,
                top_k=top_k,
                max_agents=max_agents,
                include_trace=include_trace,
            )
