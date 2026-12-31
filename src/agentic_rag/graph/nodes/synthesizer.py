"""Synthesizer: answer from numbered sources only; validate citations in code."""

from __future__ import annotations

from typing import Any

import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime

from agentic_rag.errors import RagError, UpstreamModelError
from agentic_rag.graph.deps import GraphDeps
from agentic_rag.graph.nodes.dispatcher import content_text
from agentic_rag.graph.planning import (
    build_citations,
    clean_answer,
    has_substance,
    is_not_found,
    render_sources,
    source_of,
    strip_invalid_markers,
)
from agentic_rag.graph.prompts import SYSTEM_PROMPTS, user_message
from agentic_rag.graph.state import RagState
from agentic_rag.observability import current_telemetry
from agentic_rag.runtime import RunContext, guarded_call, run_with_policy

log = structlog.get_logger("agentic_rag.graph")


def make_synthesizer(deps: GraphDeps):
    cfg = deps.cfg
    abstain = cfg.synthesizer.abstain_message

    async def answer_from_context(state: RagState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        ctx = runtime.context
        context = state.get("context", [])
        degraded = bool(state.get("degraded"))
        base: dict[str, Any] = {"answer_mode": "llm", "rounds": 0, "evidence_sufficient": None}
        if not context:  # an empty context always abstains, with no model call
            return {**base, "answer": abstain, "citations": [], "status": "insufficient_evidence", "degraded": degraded}

        messages = [
            SystemMessage(SYSTEM_PROMPTS["synthesizer"]),
            HumanMessage(user_message(render_sources(context), state["question"])),
        ]
        role_timeout = cfg.models.roles.synthesizer.timeout_s
        remaining = ctx.deadline.hard_remaining()
        # Leave a second before the hard deadline; with less than a second left the outer deadline decides.
        timeout = role_timeout if remaining <= 1 else min(role_timeout, remaining - 1)
        model = deps.chat_models["synthesizer"]

        async def attempt() -> Any:
            return await guarded_call(
                ctx.tracker,
                ctx.gates,
                "synthesizer",
                lambda: model.ainvoke(messages),
                timeout_s=timeout,
                est_tokens=sum(len(str(m.content)) for m in messages) // 4,
                describe_input=lambda: [str(m.content) for m in messages],
                **deps.identity("synthesizer"),
            )

        outcome = await run_with_policy(
            attempt,
            max_attempts=cfg.agents.agent_max_attempts,
            initial_backoff_s=cfg.agents.retry_initial_backoff_s,
            max_backoff_s=cfg.agents.retry_max_backoff_s,
            jitter=cfg.agents.retry_jitter,
            request_id=ctx.request_id,
        )
        if outcome.status != "ok":
            error = outcome.error
            if error is None or error.code == "INTERNAL":
                raise RagError("INTERNAL", "The synthesizer failed unexpectedly.")
            raise UpstreamModelError(details=error.details)
        # Before a call a spent budget (used >= max) stops it. This is the last call and the maximum is inclusive, so
        # after it only used > max is an overrun: spending exactly the maximum keeps the answer. An overrun ends the
        # query like a budget spent before the call: the extractive fallback (or BUDGET_EXCEEDED).
        ctx.tracker.check_overrun()
        text = content_text(outcome.value.content).strip()  # type: ignore[union-attr]
        # Wrappers the model copied come off first: a refusal inside <source ...> tags is still a refusal.
        text = clean_answer(text, [source_of(chunk) for chunk in context])
        if is_not_found(text):  # the refusal the prompt asks for: an honest abstention, not a degraded run
            return {**base, "answer": abstain, "citations": [], "status": "insufficient_evidence", "degraded": degraded}
        cleaned, used = strip_invalid_markers(text, valid=len(context))
        if not has_substance(cleaned):  # empty, or only markers such as "[1]": it says nothing, whatever it cites
            return {**base, "answer": abstain, "citations": [], "status": "insufficient_evidence", "degraded": True}
        citations = build_citations(context, used)
        if not used and cfg.synthesizer.require_citations:
            # The fixed message under both on_insufficient values: M1 has no grader to hedge for, and the model's own
            # uncited text (it once repeated an injected instruction) is never returned with insufficient_evidence.
            log.info(
                "synthesizer_uncited",
                request_id=ctx.request_id,
                policy=cfg.synthesizer.on_insufficient,
                answer_chars=len(cleaned),
            )
            return {**base, "answer": abstain, "citations": [], "status": "insufficient_evidence", "degraded": True}
        return {**base, "answer": cleaned, "citations": citations, "status": "answered", "degraded": degraded}

    async def synthesizer(state: RagState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        with current_telemetry().span("synthesizer") as span:
            out = await answer_from_context(state, runtime)
            span.set(
                status=out["status"],
                answer_mode=out["answer_mode"],
                degraded=out["degraded"],
                citations=len(out["citations"]),
                context_chunks=len(state.get("context", [])),
            )
            return out

    return synthesizer
