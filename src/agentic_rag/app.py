"""The Python facade: the single layer the CLI and the HTTP API wrap."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import structlog
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from agentic_rag.config.privacy import enforce_privacy, set_telemetry_env
from agentic_rag.config.rules import validate_runtime
from agentic_rag.config.schema import AppConfig
from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import Source
from agentic_rag.ingestion.pipeline import IngestionPipeline, Progress
from agentic_rag.ingestion.registry import LoaderRegistry, default_registry
from agentic_rag.ingestion.security import ensure_data_dir
from agentic_rag.llm import build_chat_models, build_embeddings
from agentic_rag.runtime import UsageTracker
from agentic_rag.store.base import ChunkStore
from agentic_rag.store.chroma import ChromaChunkStore
from agentic_rag.types import ChunkingOverrides, IngestReport

log = structlog.get_logger("agentic_rag.app")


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
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.registry = registry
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
    ) -> RagApp:
        enforce_privacy(cfg)  # the config is validated even when objects are injected
        set_telemetry_env(cfg)
        for warning in validate_runtime(cfg):
            log.warning("startup_check", message=warning)
        data_dir = ensure_data_dir(cfg.app.data_dir)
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
        )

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
        return await pipeline.ingest(sources, run_chunking=chunking, reset=reset, on_progress=on_progress)

    @staticmethod
    def _root_source(root: Any) -> Source:
        if not root.exists():
            raise RagError("NOT_FOUND", f"allowed_roots entry does not exist: {root}", {"path": str(root)})
        return Source(kind="path", uri=str(root), path=root, trusted_root=root.resolve())
