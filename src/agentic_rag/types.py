"""Shared value types. Imports only ``errors`` (and third-party libraries)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Scalar = str | int | float | bool
AgentStatus = Literal["ok", "failed", "timeout", "skipped"]
AnswerStatus = Literal["answered", "insufficient_evidence", "extractive_fallback"]
AnswerMode = Literal["llm", "extractive"]
DeadlineHit = Literal["none", "soft", "hard"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ErrorInfo(Model):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class Chunk(Model):
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Scalar] = Field(default_factory=dict)


class ScoredChunk(Chunk):
    score: float = Field(ge=0.0, le=1.0)


class RetrievedChunk(ScoredChunk):
    relevant: bool | None = None  # None = ungraded, counts as relevant


class Citation(Model):
    n: int
    chunk_id: str
    doc_id: str
    source: str
    page: int | None = None
    snippet: str


class AgentResult(Model):
    task_id: str
    round: int = 0
    sub_question: str
    status: AgentStatus
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    error: ErrorInfo | None = None
    attempts: int = 0
    latency_ms: float = 0.0


class Usage(Model):
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0  # chat and embedding calls; tokens estimated when the server reports none


class ChunkingOverrides(Model):
    strategy: Literal["recursive"] | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None


class QueryRequest(Model):
    question: str
    max_agents: int | None = Field(default=None, ge=1)
    top_k: int | None = Field(default=None, ge=1)
    filters: dict[str, Scalar] | None = None
    include_trace: bool = False


class QueryResult(Model):
    request_id: str
    status: AnswerStatus
    answer: str
    evidence_sufficient: bool | None = None
    rounds: int = 0
    degraded: bool = False
    citations: list[Citation] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    trace: list[AgentResult] | None = None
    answer_mode: AnswerMode = "llm"
    deadline_hit: DeadlineHit = "none"


class DocumentFailure(Model):
    source_uri: str
    doc_key: str | None = None
    error: ErrorInfo


class IngestReport(Model):
    request_id: str | None = None  # the id of the run: the same one the logs and the monitoring trace carry
    documents_seen: int = 0
    documents_ingested: int = 0
    documents_skipped: int = 0
    chunks_upserted: int = 0
    chunks_deleted: int = 0
    failures: list[DocumentFailure] = Field(default_factory=list)
