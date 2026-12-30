"""Graph state and shared types (AGENT: State schema). Pure typing; no I/O."""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from agentic_rag.types import AgentResult, AnswerMode, AnswerStatus, Citation, RetrievedChunk


class AgentTask(TypedDict):
    task_id: str
    round: int
    index: int
    sub_question: str


class AgentTaskInput(TypedDict):
    """The only payload a ``Send`` worker sees."""

    task: AgentTask
    request_id: str
    filters: dict[str, str | int | float | bool] | None
    top_k: int


class RagInput(TypedDict):
    question: str
    request_id: str
    filters: dict[str, str | int | float | bool] | None
    top_k: int | None  # None = retrieval.top_k


class RagOutput(TypedDict, total=False):
    answer: str | None
    citations: list[Citation]
    status: AnswerStatus
    answer_mode: AnswerMode
    evidence_sufficient: bool | None
    rounds: int
    degraded: bool
    agent_results: list[AgentResult]
    deadline_hit: Literal["none", "soft", "hard"]


class RagState(TypedDict, total=False):
    # RagInput and RagOutput fields, plus:
    question: str
    request_id: str
    filters: dict[str, str | int | float | bool] | None
    top_k: int | None
    answer: str | None
    citations: list[Citation]
    status: AnswerStatus
    answer_mode: AnswerMode
    evidence_sufficient: bool | None
    rounds: int
    degraded: bool
    deadline_hit: Literal["none", "soft", "hard"]
    plan: list[AgentTask]
    round: int
    context: list[RetrievedChunk]
    all_agents_failed: bool
    plan_degraded: bool
    sub_questions_history: Annotated[list[str], operator.add]
    agent_results: Annotated[list[AgentResult], operator.add]
