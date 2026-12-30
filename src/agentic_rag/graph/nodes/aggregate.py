"""Aggregate: merge agent results into the context the synthesizer sees."""

from __future__ import annotations

from typing import Any

from langgraph.runtime import Runtime

from agentic_rag.errors import RagError
from agentic_rag.graph.deps import GraphDeps
from agentic_rag.graph.planning import merge_context
from agentic_rag.graph.state import RagState
from agentic_rag.observability import current_telemetry
from agentic_rag.runtime import RunContext


def make_aggregate(deps: GraphDeps):
    cfg = deps.cfg

    async def merge_results(state: RagState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        ctx = runtime.context
        results = state.get("agent_results", [])
        ok = [r for r in results if r.status == "ok"]
        if not ok:
            statuses = [r.status for r in results]
            if "skipped" in statuses:
                raise RagError(
                    "REQUEST_TIMEOUT",
                    "The soft deadline passed before any evidence was collected.",
                    {"phase": "soft_deadline", "statuses": statuses},
                )
            codes = sorted({r.error.code for r in results if r.error})
            raise RagError(
                "ALL_AGENTS_FAILED",
                "Every retrieval agent failed; no answer was produced.",
                {"statuses": statuses, "error_codes": codes},
            )
        context = merge_context(
            results, max_chunks=cfg.retrieval.max_context_chunks, max_tokens=cfg.retrieval.max_context_tokens
        )
        soft = any(r.status == "skipped" for r in results) or ctx.deadline.soft_passed()
        return {
            "context": context,
            "all_agents_failed": False,
            "degraded": bool(state.get("plan_degraded")) or len(ok) != len(results),
            "deadline_hit": "soft" if soft else "none",
        }

    async def aggregate(state: RagState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        results = state.get("agent_results", [])
        with current_telemetry().span("aggregate") as span:
            counts = {s: sum(1 for r in results if r.status == s) for s in ("ok", "failed", "timeout", "skipped")}
            span.set(
                agents_total=len(results),
                agents_ok=counts["ok"],
                agents_failed=counts["failed"],
                agents_timeout=counts["timeout"],
                agents_skipped=counts["skipped"],
            )
            out = await merge_results(state, runtime)
            span.set(context_chunks=len(out["context"]), deadline_hit=out["deadline_hit"], degraded=out["degraded"])
            return out

    return aggregate
