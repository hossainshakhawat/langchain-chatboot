"""Test doubles. Built without importing any provider package (PLAN: M1.2)."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import ConfigDict, Field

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


def word_vector(text: str, dim: int = 64) -> list[float]:
    """Deterministic bag-of-words hashing vector: texts sharing words are close (cosine), unlike random fakes."""
    vec = [0.0] * dim
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % dim] += 1.0  # noqa: S324 - not security
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        vec[0], norm = 1.0, 1.0
    return [x / norm for x in vec]


class CountingEmbeddings(Embeddings):
    """Deterministic embeddings that record every call (batch sizes and texts). ``fail`` scripts exceptions."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.document_calls: list[int] = []
        self.query_calls: list[str] = []
        self.texts: list[str] = []
        self.fail: list[BaseException] = []  # popped one per call, raised before any work

    @property
    def calls(self) -> int:
        return len(self.document_calls) + len(self.query_calls)

    def _maybe_fail(self) -> None:
        if self.fail:
            raise self.fail.pop(0)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self._maybe_fail()
        self.document_calls.append(len(texts))
        self.texts.extend(texts)
        return [word_vector(t, self.dim) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self._maybe_fail()
        self.query_calls.append(text)
        return word_vector(text, self.dim)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)


class FlakyStore:
    """Wraps a store; ``fail_on`` names methods that raise once (a simulated crash) before delegating."""

    def __init__(self, inner: Any, fail_on: Sequence[str] = ()) -> None:
        self.inner = inner
        self.fail_on = list(fail_on)

    def _check(self, name: str) -> None:
        if name in self.fail_on:
            self.fail_on.remove(name)
            raise RuntimeError(f"simulated crash in {name}")

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        self._check("upsert")
        self.inner.upsert(chunks, vectors)

    def delete(self, chunk_ids: Sequence[str]) -> None:
        self._check("delete")
        self.inner.delete(chunk_ids)

    def existing_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        return self.inner.existing_ids(chunk_ids)  # type: ignore[no-any-return]

    def ids_for_doc(self, doc_id: str) -> set[str]:
        return self.inner.ids_for_doc(doc_id)  # type: ignore[no-any-return]

    async def search(self, vector: Sequence[float], *, k: int, filter: Mapping[str, Scalar] | None = None) -> list[ScoredChunk]:
        self._check("search")
        return await self.inner.search(vector, k=k, filter=filter)  # type: ignore[no-any-return]

    def count(self) -> int:
        return self.inner.count()  # type: ignore[no-any-return]

    def space(self) -> str:
        return self.inner.space()  # type: ignore[no-any-return]

    def reset(self) -> None:
        self.inner.reset()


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


class InstrumentedStore:
    """Wraps a store and records the peak number of concurrent ``search`` calls (counted at entry and exit)."""

    def __init__(self, inner: Any, delay_s: float = 0.0) -> None:
        self.inner = inner
        self.delay_s = delay_s
        self.current = 0
        self.peak = 0
        self.searches: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    async def search(
        self, vector: Sequence[float], *, k: int, filter: Mapping[str, Scalar] | None = None
    ) -> list[ScoredChunk]:
        self.current += 1
        self.peak = max(self.peak, self.current)
        self.searches.append({"k": k, "filter": dict(filter) if filter else None})
        try:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            return await self.inner.search(vector, k=k, filter=filter)  # type: ignore[no-any-return]
        finally:
            self.current -= 1


class ScriptedChatModel(BaseChatModel):
    """A chat model driven by queues. ``with_structured_output`` pops ``structured`` (the stock fake raises, S4).

    ``script`` items: ``str`` -> an AIMessage, ``AIMessage``, or an exception to raise.
    ``structured`` items: a pydantic object (parsed), a ``str`` (unparseable raw text), or an exception.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    script: list[Any] = Field(default_factory=list)
    structured: list[Any] = Field(default_factory=list)
    default_reply: str = "An answer from the sources [1]."
    delay_s: float = 0.0
    on_call: Any = None  # called (no args) at the start of every call: lets a test advance a FakeClock
    prompts: list[list[Any]] = Field(default_factory=list)
    structured_prompts: list[list[Any]] = Field(default_factory=list)

    @property
    def call_count(self) -> int:
        return len(self.prompts) + len(self.structured_prompts)

    @property
    def _llm_type(self) -> str:
        return "scripted-chat"

    def _next(self) -> AIMessage:
        item = self.script.pop(0) if self.script else self.default_reply
        if isinstance(item, BaseException):
            raise item
        return item if isinstance(item, AIMessage) else AIMessage(content=str(item))

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        self.prompts.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self._next())])

    async def _agenerate(self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        self.prompts.append(list(messages))
        if self.on_call:
            self.on_call()
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        return ChatResult(generations=[ChatGeneration(message=self._next())])

    def with_structured_output(self, schema: Any, *, include_raw: bool = False, **kwargs: Any) -> Runnable[Any, Any]:
        async def run(messages: Any) -> Any:
            self.structured_prompts.append(list(messages) if isinstance(messages, list) else [messages])
            if self.on_call:
                self.on_call()
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            item = self.structured.pop(0) if self.structured else None
            if isinstance(item, BaseException):
                raise item
            if item is None or isinstance(item, str):
                raw = AIMessage(content=item or "")
                if include_raw:
                    return {"raw": raw, "parsed": None, "parsing_error": ValueError("unparseable")}
                raise ValueError("unparseable structured output")
            raw = AIMessage(content=item.model_dump_json())
            return {"raw": raw, "parsed": item, "parsing_error": None} if include_raw else item

        return RunnableLambda(run)
