"""Abstention instead of an invented value (issue #6): the NOT_FOUND refusal. Real LangGraph, scripted models."""

from __future__ import annotations

import pytest

from agentic_rag.graph.planning import is_not_found
from tests.fakes import ScriptedChatModel
from tests.integration.test_graph import ask, make_deps

ABSTAIN = "I could not find enough information in the indexed documents to answer this."


async def test_the_prompts_tell_the_model_to_refuse_with_the_sentinel() -> None:
    synth = ScriptedChatModel()
    await ask(make_deps(synth=synth))
    system, user = synth.prompts[0][0].content, synth.prompts[0][-1].content
    assert isinstance(system, str) and isinstance(user, str)
    assert "NOT_FOUND" in system and "same subject" in system and "outside knowledge" in system
    assert "NOT_FOUND" in user[user.index("</sources>") :]  # also in the reminder the model reads last


@pytest.mark.parametrize("reply", ["NOT_FOUND", "NOT_FOUND.", "not_found [1]"])
async def test_the_not_found_sentinel_becomes_a_clean_abstention(reply: str) -> None:
    result = await ask(make_deps(synth=ScriptedChatModel(script=[reply])))
    assert result.status == "insufficient_evidence" and result.answer == ABSTAIN and result.citations == []
    assert result.degraded is False  # the model did its job: an honest refusal is not a degraded run


async def test_the_sentinel_inside_a_real_answer_is_not_a_refusal() -> None:
    result = await ask(make_deps(synth=ScriptedChatModel(script=["The code NOT_FOUND is documented in [1]."])))
    assert result.status == "answered"


@pytest.mark.parametrize("text", ["NOT_FOUND", "NOT_FOUND.", "  not_found\n", "NOT_FOUND [1]", "**NOT_FOUND**"])
def test_the_not_found_sentinel_is_recognised(text: str) -> None:
    assert is_not_found(text) is True


@pytest.mark.parametrize(
    "text", ["The sources say NOT_FOUND is the code", "Not found in the ferry guide", "", "[1] NOT_FOUND", "NOT_FOUNDED"]
)
def test_only_a_reply_that_starts_with_the_sentinel_is_a_refusal(text: str) -> None:
    assert is_not_found(text) is False
