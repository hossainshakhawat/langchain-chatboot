"""The ``ChunkStore`` protocol: stores and searches PRECOMPUTED vectors; never calls an embedding model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from agentic_rag.types import Chunk, Scalar, ScoredChunk


@runtime_checkable
class ChunkStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Idempotent by ``chunk_id``: an existing id is overwritten."""
        ...

    def delete(self, chunk_ids: Sequence[str]) -> None: ...

    def existing_ids(self, chunk_ids: Sequence[str]) -> set[str]: ...

    def ids_for_doc(self, doc_id: str) -> set[str]: ...

    async def search(
        self, vector: Sequence[float], *, k: int, filter: Mapping[str, Scalar] | None = None
    ) -> list[ScoredChunk]: ...

    def count(self) -> int: ...

    def space(self) -> str: ...

    def reset(self) -> None:
        """Drop and recreate the collection."""
        ...


def score_from_distance(distance: float) -> float:
    """Cosine distance to a 0..1 score: ``clamp(1 - distance, 0, 1)``."""
    return min(1.0, max(0.0, 1.0 - float(distance)))
