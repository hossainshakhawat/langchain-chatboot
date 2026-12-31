"""Dispatcher: plan 1..M sub-questions. Structured output first, then the tolerant parser, then one task."""

from __future__ import annotations

from typing import Any

import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime

from agentic_rag.graph.deps import GraphDeps
from agentic_rag.graph.parsing import clean_questions, parse_dispatch_plan
from agentic_rag.graph.planning import normalize_plan
from agentic_rag.graph.prompts import DISPATCHER, USER_DISPATCH
from agentic_rag.graph.schemas import DispatchPlan
from agentic_rag.graph.state import RagState
from agentic_rag.observability import current_telemetry
from agentic_rag.runtime import RunContext, guarded_call, run_with_policy

log = structlog.get_logger("agentic_rag.graph")


def content_text(content: Any) -> str:
    """AIMessage content may be a string or a list of blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b if isinstance(b, str) else str(b.get("text", "")) for b in content if b)
    return str(content or "")


def make_dispatcher(deps: GraphDeps):
    cfg = deps.cfg

    async def plan_questions(state: RagState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        ctx, question = runtime.context, state["question"]
        cap = cfg.dispatcher.max_subquestions
        if cfg.dispatcher.strategy == "passthrough":
            tasks = normalize_plan([question], question=question, max_subquestions=cap)
            return {"plan": tasks, "round": 0, "sub_questions_history": [question], "plan_degraded": False}

        messages = [
            SystemMessage(DISPATCHER.format(max_subquestions=cap)),
            HumanMessage(USER_DISPATCH.format(question=question)),
        ]
        model = deps.chat_models["dispatcher"]

        async def call() -> Any:
            try:
                structured = model.with_structured_output(DispatchPlan, include_raw=True)
            except NotImplementedError:
                return await model.ainvoke(messages)
            return await structured.ainvoke(messages)

        async def attempt() -> Any:
            return await guarded_call(
                ctx.tracker,
                ctx.gates,
                "dispatcher",
                call,
                timeout_s=cfg.models.roles.dispatcher.timeout_s,
                est_tokens=sum(len(str(m.content)) for m in messages) // 4,
                describe_input=lambda: [str(m.content) for m in messages],
                **deps.identity("dispatcher"),
            )

        outcome = await run_with_policy(
            attempt,
            max_attempts=cfg.agents.agent_max_attempts,
            initial_backoff_s=cfg.agents.retry_initial_backoff_s,
            max_backoff_s=cfg.agents.retry_max_backoff_s,
            jitter=cfg.agents.retry_jitter,
            request_id=ctx.request_id,
        )
        subs: list[str] | None = None
        degraded = False
        if outcome.status == "ok":
            value = outcome.value
            parsed = value.get("parsed") if isinstance(value, dict) else None
            raw = value.get("raw") if isinstance(value, dict) else value
            if isinstance(parsed, DispatchPlan):
                subs = clean_questions(parsed.sub_questions, cap) or None
            if subs is None:  # parse or schema error: try the raw text before giving up
                degraded = True
                text = content_text(getattr(raw, "content", raw))
                subs = parse_dispatch_plan(text, question=question, max_subquestions=cap)
        else:
            degraded = True
        if subs is None:
            degraded = True
            code = getattr(outcome.error, "code", "parse")
            log.warning("dispatcher_fallback", request_id=ctx.request_id, error_code=code)
        else:
            log.info("dispatcher_plan", request_id=ctx.request_id, tasks=len(subs), degraded=degraded)
        tasks = normalize_plan(subs or [], question=question, max_subquestions=cap)
        return {
            "plan": tasks,
            "round": 0,
            "sub_questions_history": [t["sub_question"] for t in tasks],
            "plan_degraded": degraded,
        }

    async def dispatcher(state: RagState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        with current_telemetry().span("dispatcher") as span:
            out = await plan_questions(state, runtime)
            span.set(planned_tasks=len(out["plan"]), plan_degraded=out["plan_degraded"])
            span.content(input=state["question"], output=lambda: [t["sub_question"] for t in out["plan"]])
            return out

    return dispatcher
