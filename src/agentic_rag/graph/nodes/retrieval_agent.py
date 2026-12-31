"""Retrieval agent: embed the sub-question, search the store. Never raises (except budget and cancellation)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import structlog
from langgraph.runtime import Runtime

from agentic_rag.errors import BudgetExceeded
from agentic_rag.graph.deps import GraphDeps
from agentic_rag.graph.state import AgentTaskInput
from agentic_rag.observability import current_telemetry
from agentic_rag.runtime import RunContext, error_info, guarded_call, run_with_policy
from agentic_rag.types import AgentResult, ErrorInfo, RetrievedChunk, ScoredChunk

log = structlog.get_logger("agentic_rag.graph")


def to_retrieved(hit: ScoredChunk) -> RetrievedChunk:
    return RetrievedChunk(**hit.model_dump(), relevant=None)


def make_retrieval_agent(deps: GraphDeps):
    cfg = deps.cfg

    async def search_task(payload: AgentTaskInput, runtime: Runtime[RunContext]) -> dict[str, Any]:
        ctx, task = runtime.context, payload["task"]
        started = time.monotonic()

        def finish(status: str, chunks: list[RetrievedChunk], error: ErrorInfo | None, attempts: int) -> dict[str, Any]:
            result = AgentResult(
                task_id=task["task_id"],
                round=task["round"],
                sub_question=task["sub_question"],
                status=status,  # type: ignore[arg-type]
                chunks=chunks,
                error=error,
                attempts=attempts,
                latency_ms=round((time.monotonic() - started) * 1000, 1),
            )
            ctx.progress.append(result)  # survives graph cancellation (hard deadline)
            log.info(
                "agent_finished", request_id=ctx.request_id, task_id=task["task_id"], status=status, attempts=attempts,
                latency_ms=result.latency_ms, error_code=error.code if error else None,
            )  # fmt: skip
            return {"agent_results": [result]}

        try:
            if ctx.deadline.soft_passed():
                return finish("skipped", [], None, 0)
            vector: list[float] | None = None
            skipped = False

            async def attempt() -> list[ScoredChunk]:
                nonlocal vector, skipped
                if vector is None:
                    if ctx.deadline.soft_passed():
                        skipped = True
                        raise _SoftDeadline
                    question = task["sub_question"]
                    vector = await guarded_call(
                        ctx.tracker,
                        ctx.gates,
                        "embed",
                        lambda: deps.embeddings.aembed_query(question),
                        timeout_s=cfg.agents.agent_timeout_s,
                        est_tokens=len(question) // 4,
                        describe_input=lambda: question,
                        **deps.identity("embed"),
                    )
                if ctx.deadline.soft_passed():
                    skipped = True
                    raise _SoftDeadline
                async with asyncio.timeout(cfg.agents.agent_timeout_s):
                    return await deps.store.search(vector, k=payload["top_k"], filter=payload["filters"])

            outcome = await run_with_policy(
                attempt,
                max_attempts=cfg.agents.agent_max_attempts,
                initial_backoff_s=cfg.agents.retry_initial_backoff_s,
                max_backoff_s=cfg.agents.retry_max_backoff_s,
                jitter=cfg.agents.retry_jitter,
                request_id=ctx.request_id,
            )
            if skipped:
                return finish("skipped", [], None, outcome.attempts)
            if outcome.status == "ok":
                return finish("ok", [to_retrieved(h) for h in outcome.value or []], None, outcome.attempts)
            error = outcome.error or ErrorInfo(code="INTERNAL", message="unknown")
            if error.code == "INTERNAL":  # a programming error inside the step: isolate it, report it as a crash
                error = ErrorInfo(code="AGENT_CRASH", message="The retrieval agent crashed.", details=error.details)
            return finish(outcome.status, [], error, outcome.attempts)
        except BudgetExceeded:
            raise
        except Exception as exc:  # noqa: BLE001 - a raising branch would discard the whole super-step (S1c)
            info = error_info(exc)
            crash = ErrorInfo(code="AGENT_CRASH", message="The retrieval agent crashed.", details=info.details)
            return finish("failed", [], crash, 0)

    async def retrieval_agent(payload: AgentTaskInput, runtime: Runtime[RunContext]) -> dict[str, Any]:
        with current_telemetry().span("retrieval_agent", kind="retriever", task_id=payload["task"]["task_id"]) as span:
            try:
                out = await search_task(payload, runtime)
            except BudgetExceeded:
                # Re-raised: the exception marks the span; the status and code say the same thing the result would.
                span.set(status="failed", error_code="BUDGET_EXCEEDED")
                raise
            result: AgentResult = out["agent_results"][0]
            # One convention with the children: a failed or timed-out agent is ERROR and carries the code its child
            # spans carry. Only the SPAN says TIMEOUT for a timed-out step (embed or search); the AgentResult, the
            # agent_finished log line and the ALL_AGENTS_FAILED error details keep the classified public code
            # (UPSTREAM_MODEL_ERROR, from runtime.error_info), which must not change. status=timeout and task_id on
            # the span correlate it with them. Any other failure keeps the classified code on the span too.
            code = "TIMEOUT" if result.status == "timeout" else (result.error.code if result.error else None)
            span.set(
                status=result.status,
                attempts=result.attempts,
                latency_ms=result.latency_ms,
                hits=len(result.chunks),
                top_score=max((c.score for c in result.chunks), default=None),
                error_code=code,
            )
            if result.status in ("failed", "timeout"):
                span.level("ERROR", code or "exception")
            span.content(input=payload["task"]["sub_question"])
            return out

    return retrieval_agent


class _SoftDeadline(Exception):
    """Internal: the soft deadline passed before a step started."""
