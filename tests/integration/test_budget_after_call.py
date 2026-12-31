"""The token budget is also checked after the synthesizer's call (issue #10).

Before a call, a spent budget (used >= max_tokens_per_request) stops it. After the synthesizer's call the maximum is
inclusive: only used > max discards the answer for the extractive fallback; spending exactly the maximum keeps it.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from agentic_rag.errors import RagError
from tests.fakes import ScriptedChatModel
from tests.integration.test_graph import ask, make_deps


def spent(reply: str, tokens_in: int, tokens_out: int) -> AIMessage:
    usage = {"input_tokens": tokens_in, "output_tokens": tokens_out, "total_tokens": tokens_in + tokens_out}
    return AIMessage(content=reply, usage_metadata=usage)  # type: ignore[arg-type]


async def test_a_synthesizer_call_that_overspends_the_budget_degrades_to_the_extractive_fallback() -> None:
    """A 400-token budget used to finish as 'answered' after a 1,472-token query."""
    synth = ScriptedChatModel(script=[spent("The bearing must stay under 70 degrees [1].", 1401, 71)])
    result = await ask(make_deps(synth=synth, limits={"max_tokens_per_request": 400}))
    assert result.status == "extractive_fallback" and result.answer_mode == "extractive" and result.degraded is True
    assert result.citations and result.usage.input_tokens >= 1401  # the call that was paid for stays visible


async def test_an_overspending_synthesizer_raises_budget_exceeded_when_the_fallback_is_off() -> None:
    synth = ScriptedChatModel(script=[spent("The bearing must stay under 70 degrees [1].", 1401, 71)])
    deps = make_deps(synth=synth, limits={"max_tokens_per_request": 400, "extractive_fallback": False})
    with pytest.raises(RagError) as info:
        await ask(deps)
    assert info.value.code == "BUDGET_EXCEEDED" and info.value.details["used"] >= 1401


async def test_a_synthesizer_call_that_uses_exactly_the_maximum_keeps_its_answer() -> None:
    """The maximum is inclusive: only more than max_tokens_per_request discards the answer (one over does)."""
    reply = "The bearing must stay under 70 degrees [1]."
    # The query's own embedding calls cost the same each time, so the synthesizer's share sets the total.
    probe = await ask(make_deps(synth=ScriptedChatModel(script=[spent(reply, 100, 20)])))
    embedding_tokens = probe.usage.input_tokens + probe.usage.output_tokens - 120
    exactly = 400 - embedding_tokens - 71  # input tokens that make the total exactly 400

    at_limit = await ask(
        make_deps(synth=ScriptedChatModel(script=[spent(reply, exactly, 71)]), limits={"max_tokens_per_request": 400})
    )
    assert at_limit.usage.input_tokens + at_limit.usage.output_tokens == 400
    assert at_limit.status == "answered" and at_limit.answer_mode == "llm" and at_limit.degraded is False

    over = await ask(
        make_deps(synth=ScriptedChatModel(script=[spent(reply, exactly + 1, 71)]), limits={"max_tokens_per_request": 400})
    )
    assert over.usage.input_tokens + over.usage.output_tokens == 401
    assert over.status == "extractive_fallback" and over.degraded is True


async def test_an_answer_that_stays_inside_the_budget_is_still_answered() -> None:
    synth = ScriptedChatModel(script=[spent("The bearing must stay under 70 degrees [1].", 100, 20)])
    result = await ask(make_deps(synth=synth, limits={"max_tokens_per_request": 400}))
    assert result.status == "answered" and result.degraded is False


async def test_the_embed_call_may_cross_the_budget_and_its_retrieval_still_reaches_the_fallback() -> None:
    """The embedding alone (7 tokens) crosses a 5-token limit. The check comes before every call, not after the
    ones that lead to the synthesizer, so the search still runs; the synthesizer's own check then stops it before
    it starts, and the excerpts the embedding paid for are what the fallback returns."""
    synth = ScriptedChatModel(script=[spent("The bearing must stay under 70 degrees [1].", 10, 5)])
    result = await ask(make_deps(synth=synth, limits={"max_tokens_per_request": 5}))
    assert result.usage.llm_calls == 1  # only the embedding was called ...
    assert result.usage.input_tokens + result.usage.output_tokens > 5  # ... and it alone crossed the limit
    assert result.status == "extractive_fallback" and result.answer_mode == "extractive"
    assert result.citations and "[1]" in (result.answer or "")  # the retrieved excerpts, numbered
    assert synth.call_count == 0  # synthesis never started
