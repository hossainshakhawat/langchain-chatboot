"""Test doubles. Built without importing any provider package (PLAN: M1.2)."""

from __future__ import annotations

import asyncio
import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

from agentic_rag.config.schema import AppConfig
from agentic_rag.types import Chunk, Scalar, ScoredChunk

LOCAL_SPEC = {"provider": "ollama", "model": "chat-model", "base_url": "http://127.0.0.1:11434"}
EMBED_SPEC = {"provider": "ollama", "model": "embed-model"}


def merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def config_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "version": 1,
        "models": {"chat": dict(LOCAL_SPEC), "embeddings": dict(EMBED_SPEC)},
    }
    return merge(base, overrides)


def make_config(**overrides: Any) -> AppConfig:
    """A valid in-memory config (schema validation only, no guard)."""
    return AppConfig.model_validate(config_dict(**overrides))


class FakeClock:
    """Injected as ``Deadline``'s clock so deadline tests never sleep."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def sleep_forever() -> None:
    await asyncio.sleep(3600)


def as_list(vector: Sequence[float]) -> list[float]:
    return [float(x) for x in vector]


class InMemoryStore:
    """A reference ``ChunkStore`` (brute-force cosine). Second backend of the contract suite."""

    def __init__(self) -> None:
        self.rows: dict[str, tuple[Chunk, list[float]]] = {}
        self.upsert_calls = 0
        self.chunks_written = 0

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        assert len(chunks) == len(vectors)
        self.upsert_calls += 1
        self.chunks_written += len(chunks)
        for chunk, vector in zip(chunks, vectors, strict=True):
            self.rows[chunk.chunk_id] = (chunk, as_list(vector))

    def delete(self, chunk_ids: Sequence[str]) -> None:
        for cid in chunk_ids:
            self.rows.pop(cid, None)

    def existing_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        return {cid for cid in chunk_ids if cid in self.rows}

    def ids_for_doc(self, doc_id: str) -> set[str]:
        return {cid for cid, (chunk, _) in self.rows.items() if chunk.doc_id == doc_id}

    async def search(
        self, vector: Sequence[float], *, k: int, filter: Mapping[str, Scalar] | None = None
    ) -> list[ScoredChunk]:
        scored: list[tuple[float, ScoredChunk]] = []
        for chunk, stored in self.rows.values():
            if filter and any(chunk.metadata.get(key) != value for key, value in filter.items()):
                continue
            dot = sum(a * b for a, b in zip(vector, stored, strict=True))
            norm = math.sqrt(sum(a * a for a in vector)) * math.sqrt(sum(b * b for b in stored)) or 1.0
            cosine = dot / norm
            scored.append((cosine, ScoredChunk(**chunk.model_dump(), score=min(1.0, max(0.0, cosine)))))
        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [chunk for _, chunk in scored[:k]]

    def count(self) -> int:
        return len(self.rows)

    def space(self) -> str:
        return "cosine"

    def reset(self) -> None:
        self.rows.clear()
