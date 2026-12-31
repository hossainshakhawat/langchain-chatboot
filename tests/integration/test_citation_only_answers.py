"""An answer made only of citation markers is not an answer (issue #7)."""

from __future__ import annotations

import pytest

from agentic_rag.graph.planning import has_substance
from tests.fakes import ScriptedChatModel
from tests.integration.test_graph import ask, make_deps

ABSTAIN = "I could not find enough information in the indexed documents to answer this."


@pytest.mark.parametrize("policy", ["hedge", "abstain"])
@pytest.mark.parametrize("reply", ["[1]", "[1] [2]", " [2].\n", "[1],[2];"])
async def test_an_answer_made_only_of_citation_markers_is_not_an_answer(policy: str, reply: str) -> None:
    """QA saw 11 of 72 answers that were just '[1]' with status answered and degraded false."""
    result = await ask(make_deps(synth=ScriptedChatModel(script=[reply]), synthesizer={"on_insufficient": policy}))
    assert result.status == "insufficient_evidence" and result.answer == ABSTAIN
    assert result.citations == [] and result.degraded is True and result.answer_mode == "llm"


async def test_markers_are_not_substance_even_when_citations_are_not_required() -> None:
    synth = ScriptedChatModel(script=["[1]"])
    result = await ask(make_deps(synth=synth, synthesizer={"require_citations": False}))
    assert result.status == "insufficient_evidence" and result.answer == ABSTAIN


async def test_a_one_word_answer_with_a_marker_is_still_an_answer() -> None:
    result = await ask(make_deps(synth=ScriptedChatModel(script=["Four [1]"])))
    assert result.status == "answered" and result.answer == "Four [1]" and result.citations


@pytest.mark.parametrize("text", ["", "   ", "[1]", "[1] [2]", " [3].\n", "[1],[2];", "…[1]…"])
def test_an_answer_with_nothing_but_markers_has_no_substance(text: str) -> None:
    assert has_substance(text) is False


@pytest.mark.parametrize("text", ["Four [1]", "9", "No [1]", "Ja, vier [2]", "বিয়ারিং ৭০ [1]"])
def test_a_short_real_answer_has_substance(text: str) -> None:
    assert has_substance(text) is True
