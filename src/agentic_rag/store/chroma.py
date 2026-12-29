"""Chroma adapter behind ``ChunkStore`` (ADR-003): the ``chromadb`` client is used directly, with vectors we supply."""

from __future__ import annotations

import asyncio
import re
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import chromadb
import structlog
from chromadb.config import Settings

from agentic_rag.errors import RagError
from agentic_rag.store.base import score_from_distance
from agentic_rag.types import Chunk, Scalar, ScoredChunk

COLLECTION_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]$")
SPACE = "cosine"
log = structlog.get_logger("agentic_rag.store")


def translate_filter(filter: Mapping[str, Scalar] | None) -> dict[str, Any] | None:
    """Chroma rejects ``where={}`` and multi-key dicts: none -> no where, one key -> {k: v}, many -> $and."""
    if not filter:
        return None
    items = [{key: value} for key, value in filter.items()]
    return items[0] if len(items) == 1 else {"$and": items}


class ChromaChunkStore:
    def __init__(
        self,
        path: Path,
        collection: str,
        *,
        embedding_model: str,
        max_batch: int | None = None,
        verify: bool = True,
    ) -> None:
        if not COLLECTION_NAME.match(collection):
            raise RagError(
                "CONFIG_INVALID",
                "Collection names need 3-512 characters from [a-zA-Z0-9._-], starting and ending alphanumeric.",
                {"field": "vector_store.collection"},
            )
        self.name = collection
        self.embedding_model = embedding_model
        try:  # every place the store creates or opens files in data_dir: an OS failure is a config problem
            Path(path).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
            self._max_batch = max_batch or int(self._client.get_max_batch_size())
            self._collection = self._open()
        except (OSError, sqlite3.Error, chromadb.errors.InternalError) as exc:  # the last is Chroma's own
            raise RagError(
                "CONFIG_INVALID",
                f"The vector store directory cannot be opened or created: {type(exc).__name__}.",
                {"field": "app.data_dir", "path": str(path), "reason": type(exc).__name__},
            ) from None
        self._dimension: int | None = None
        if verify:
            self._verify()

    # ------------------------------------------------------------ open and verify

    def _open(self) -> Any:
        # embedding_function=None: Chroma's default function would download a model; we always pass vectors.
        return self._client.get_or_create_collection(
            self.name,
            embedding_function=None,
            configuration={"hnsw": {"space": SPACE}},  # type: ignore[arg-type]
            metadata={"embedding_model": self.embedding_model},
        )

    def _verify(self) -> None:
        found = (self._collection.metadata or {}).get("embedding_model")
        if found != self.embedding_model:
            raise RagError(
                "EMBEDDING_MISMATCH",
                "The index was built with a different embedding model. Re-ingest with --reset to rebuild it.",
                {"expected": self.embedding_model, "found": found},
            )
        space = self.space()
        if space != SPACE:
            raise RagError(
                "EMBEDDING_MISMATCH",
                "The index uses a different distance space. Re-ingest with --reset to rebuild it.",
                {"space": space, "expected": SPACE},
            )

    def space(self) -> str:
        return str(self._collection.configuration["hnsw"]["space"])

    # ------------------------------------------------------------ dimension guard

    def _known_dimension(self) -> int | None:
        if self._dimension is None:
            recorded = (self._collection.metadata or {}).get("dimension")
            if isinstance(recorded, int):
                self._dimension = recorded
            elif self.count() > 0:
                peek = self._collection.get(limit=1, include=["embeddings"])
                embeddings = peek.get("embeddings")
                if embeddings is not None and len(embeddings) > 0:
                    self._dimension = len(embeddings[0])
        return self._dimension

    def _record_dimension(self, dimension: int) -> None:
        self._dimension = dimension
        try:
            self._collection.modify(metadata={"embedding_model": self.embedding_model, "dimension": dimension})
        except Exception:  # noqa: BLE001 - recording is advisory; the dimension is re-derived from stored vectors
            log.warning("chroma_dimension_not_recorded")

    # ------------------------------------------------------------ writes

    def _slices(self, items: Sequence[Any]) -> list[Sequence[Any]]:
        return [items[i : i + self._max_batch] for i in range(0, len(items), self._max_batch)]

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise RagError("INTERNAL", "Chunks and vectors differ in length.")
        if not chunks:
            return
        dimensions = {len(v) for v in vectors}
        known = self._known_dimension()
        if len(dimensions) != 1 or (known is not None and dimensions != {known}):
            raise RagError(
                "EMBEDDING_MISMATCH",
                "Vector dimension differs from the index. Re-ingest with --reset to rebuild it.",
                {"expected_dimension": known, "got": sorted(dimensions)},
            )
        for lo in range(0, len(chunks), self._max_batch):
            batch = slice(lo, lo + self._max_batch)
            self._collection.upsert(
                ids=[c.chunk_id for c in chunks[batch]],
                embeddings=[list(map(float, v)) for v in vectors[batch]],
                documents=[c.text for c in chunks[batch]],
                metadatas=[dict(c.metadata) or None for c in chunks[batch]],
            )
        if known is None:
            self._record_dimension(dimensions.pop())

    def delete(self, chunk_ids: Sequence[str]) -> None:
        for batch in self._slices(list(chunk_ids)):
            self._collection.delete(ids=list(batch))

    def reset(self) -> None:
        self._client.delete_collection(self.name)
        self._collection = self._open()
        self._dimension = None

    # ------------------------------------------------------------ reads

    def existing_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        found: set[str] = set()
        for batch in self._slices(list(chunk_ids)):
            found.update(self._collection.get(ids=list(batch), include=[])["ids"])
        return found

    def ids_for_doc(self, doc_id: str) -> set[str]:
        return set(self._collection.get(where={"doc_id": doc_id}, include=[])["ids"])

    def count(self) -> int:
        return int(self._collection.count())

    def _query(self, vector: Sequence[float], k: int, where: dict[str, Any] | None) -> list[ScoredChunk]:
        if self.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[list(map(float, vector))],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits: list[ScoredChunk] = []
        for cid, text, meta, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
        ):
            metadata = dict(meta or {})
            hits.append(
                ScoredChunk(
                    chunk_id=cid,
                    doc_id=str(metadata.get("doc_id", "")),
                    text=text or "",
                    metadata=metadata,
                    score=score_from_distance(distance),
                )
            )
        return hits

    async def search(
        self, vector: Sequence[float], *, k: int, filter: Mapping[str, Scalar] | None = None
    ) -> list[ScoredChunk]:
        return await asyncio.to_thread(self._query, vector, k, translate_filter(filter))
