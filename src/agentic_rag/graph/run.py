"""Running one query: deadlines, the extractive fallback and the result shape (AGENT: Deadlines)."""

from __future__ import annotations

import asyncio
from typing import Any

import structlog
from langgraph.errors import GraphRecursionError

from agentic_rag.config.schema import AppConfig
from agentic_rag.errors import BudgetExceeded, RagError, UpstreamModelError
from agentic_rag.graph.deps import GraphDeps
from agentic_rag.graph.planning import extractive_answer, merge_context
from agentic_rag.observability import current_telemetry
from agentic_rag.observability.logging import question_fields
from agentic_rag.runtime import Deadline, RunContext, UsageTracker, new_request_id
from agentic_rag.types import AgentResult, DeadlineHit, QueryResult

log = structlog.get_logger("agentic_rag.graph")
RECURSION_LIMIT = 10  # 4R + 10 with R = 0 (AGENT: Loop cap)


def _trace(results: list[AgentResult], include: bool) -> list[AgentResult] | None:
    return sorted(results, key=lambda r: (r.round, r.task_id)) if include else None


def extractive_result(
    cfg: AppConfig, ctx: RunContext, *, deadline_hit: DeadlineHit, include_trace: bool
) -> QueryResult | None:
    """Top merged chunks as numbered excerpts, from ``ctx.progress``. No model call, no network."""
    if not cfg.limits.extractive_fallback:
        return None
    chunks = merge_context(
        ctx.progress, max_chunks=cfg.retrieval.max_context_chunks, max_tokens=cfg.retrieval.max_context_tokens
    )
    if not chunks:
        return None
    text, citations = extractive_answer(chunks, max_chunks=cfg.limits.extractive_max_chunks)
    return QueryResult(
        request_id=ctx.request_id,
        status="extractive_fallback",
        answer=text,
        evidence_sufficient=None,
        rounds=0,
        degraded=True,
        citations=citations,
        usage=ctx.tracker.snapshot(),
        trace=_trace(ctx.progress, include_trace),
        answer_mode="extractive",
        deadline_hit=deadline_hit,
    )


async def run_query(
    graph: Any,
    deps: GraphDeps,
    question: str,
    *,
    request_id: str | None = None,
    filters: dict[str, Any] | None = None,
    top_k: int | None = None,
    max_agents: int | None = None,
    include_trace: bool = False,
    tracker: UsageTracker | None = None,
) -> QueryResult:
    """Run one query as one trace: the root span reports the outcome; failures record their code and re-raise."""
    request_id = request_id or new_request_id()
    with current_telemetry().span("rag.query", request_id=request_id, question_chars=len(question)) as span:
        span.content(input=question)
        result = await _run_query(
            graph,
            deps,
            question,
            request_id=request_id,
            filters=filters,
            top_k=top_k,
            max_agents=max_agents,
            include_trace=include_trace,
            tracker=tracker,
        )
        span.set(
            status=result.status,
            answer_mode=result.answer_mode,
            degraded=result.degraded,
            deadline_hit=result.deadline_hit,
            rounds=result.rounds,
            citations=len(result.citations),
            answer_chars=len(result.answer),
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            llm_calls=result.usage.llm_calls,
        )
        span.content(output=lambda: result.answer)
        # The level and a short text make the run visible in a trace list: ERROR is set by the exception path above.
        if result.status == "extractive_fallback":
            span.level("WARNING", "extractive_fallback")
        elif result.degraded:
            span.level("WARNING", "degraded")
        return result


async def _run_query(
    graph: Any,
    deps: GraphDeps,
    question: str,
    *,
    request_id: str,
    filters: dict[str, Any] | None,
    top_k: int | None,
    max_agents: int | None,
    include_trace: bool,
    tracker: UsageTracker | None,
) -> QueryResult:
    cfg = deps.cfg
    ctx = RunContext(
        request_id=request_id,
        tracker=tracker or UsageTracker(cfg.limits.max_tokens_per_request),
        deadline=Deadline(cfg.limits.soft_deadline_s, cfg.limits.request_timeout_s, deps.clock),
    )
    n = cfg.agents.max_concurrent_agents
    config = {"max_concurrency": min(max_agents or n, n), "recursion_limit": RECURSION_LIMIT}
    log.info("query_started", request_id=request_id, **question_fields(question, log_text=cfg.app.log_document_text))
    payload = {"question": question, "request_id": request_id, "filters": filters, "top_k": top_k}

    def soft_or_none() -> DeadlineHit:
        return "soft" if ctx.deadline.soft_passed() else "none"

    try:
        async with asyncio.timeout(cfg.limits.request_timeout_s) as scope:
            out = await graph.ainvoke(payload, config, context=ctx)
    except TimeoutError:
        if not scope.expired():
            raise RagError("INTERNAL", "An internal timeout occurred.") from None
        fallback = extractive_result(cfg, ctx, deadline_hit="hard", include_trace=include_trace)
        if fallback is None:
            raise RagError(
                "REQUEST_TIMEOUT",
                f"The request exceeded {cfg.limits.request_timeout_s:g} s and no evidence was collected.",
                {"phase": "hard_deadline"},
            ) from None
        log.warning("query_hard_deadline", request_id=request_id, usage_calls=fallback.usage.llm_calls)
        return fallback
    except (BudgetExceeded, UpstreamModelError) as error:
        fallback = extractive_result(cfg, ctx, deadline_hit=soft_or_none(), include_trace=include_trace)
        if fallback is None:
            raise
        log.warning("query_extractive_fallback", request_id=request_id, error_code=error.code)
        return fallback
    except RagError:
        raise
    except GraphRecursionError:
        raise RagError("LOOP_LIMIT_EXCEEDED", "The graph exceeded its step limit (a routing bug).") from None
    except Exception as exc:  # noqa: BLE001 - programming errors are reported, never masked as a fallback
        log.error("query_internal_error", request_id=request_id, error_type=type(exc).__name__)
        raise RagError("INTERNAL", "An internal error occurred.", {"error_type": type(exc).__name__}) from None

    result = QueryResult(
        request_id=request_id,
        status=out["status"],
        answer=out.get("answer") or "",
        evidence_sufficient=out.get("evidence_sufficient"),
        rounds=out.get("rounds", 0),
        degraded=bool(out.get("degraded")),
        citations=out.get("citations", []),
        usage=ctx.tracker.snapshot(),
        trace=_trace(out.get("agent_results", []), include_trace),
        answer_mode=out.get("answer_mode", "llm"),
        deadline_hit=out.get("deadline_hit", "none"),
    )
    log.info("query_finished", request_id=request_id, status=result.status, degraded=result.degraded)
    return result
