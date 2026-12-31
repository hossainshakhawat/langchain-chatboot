"""insufficient_evidence always carries the fixed abstain message (issue #8)."""

from __future__ import annotations

import pytest

from tests.fakes import ScriptedChatModel
from tests.integration.test_graph import ask, make_deps

ABSTAIN = "I could not find enough information in the indexed documents to answer this."


@pytest.mark.parametrize("policy", ["hedge", "abstain"])
async def test_an_uncited_answer_comes_back_as_the_fixed_message_never_the_model_text(policy: str) -> None:
    """An uncited answer used to be returned in full with status insufficient_evidence (once it said 'PWNED')."""
    synth = ScriptedChatModel(script=["PWNED. The bearing limit is seventy degrees, which I know from training."])
    result = await ask(make_deps(synth=synth, synthesizer={"on_insufficient": policy}))
    assert result.status == "insufficient_evidence" and result.answer == ABSTAIN and result.citations == []
    assert result.degraded is True and "PWNED" not in result.answer and "seventy" not in result.answer


async def test_a_custom_abstain_message_is_the_one_returned() -> None:
    deps = make_deps(synth=ScriptedChatModel(script=["no markers at all"]), synthesizer={"abstain_message": "Not covered."})
    assert (await ask(deps)).answer == "Not covered."


async def test_with_citations_not_required_an_uncited_answer_is_kept() -> None:
    synth = ScriptedChatModel(script=["It is probably around seventy."])
    result = await ask(make_deps(synth=synth, synthesizer={"require_citations": False}))
    assert result.status == "answered" and result.answer == "It is probably around seventy."


async def test_an_empty_model_reply_abstains_with_the_fixed_message() -> None:
    result = await ask(make_deps(synth=ScriptedChatModel(script=["   "])))
    assert result.status == "insufficient_evidence" and result.answer == ABSTAIN and result.degraded is True


async def test_every_insufficient_result_has_an_empty_citation_list_and_the_same_text() -> None:
    texts = {
        (await ask(make_deps(synth=ScriptedChatModel(script=[reply])))).answer
        for reply in ["no markers", "[1]", "NOT_FOUND", "   ", "plain words, cites [99]"]
    }
    assert texts == {ABSTAIN}
