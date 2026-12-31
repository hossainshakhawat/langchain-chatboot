"""Source tags and local paths never reach the answer text (issue #9)."""

from __future__ import annotations

import time

import pytest

from agentic_rag.graph.planning import clean_answer
from tests.fakes import ScriptedChatModel
from tests.integration.test_graph import ask, make_deps

SOURCE = "file:///opt/data/projects/qa/corpus/pump_station_riverside_guide.md"
ABSTAIN = "I could not find enough information in the indexed documents to answer this."


def test_raw_source_tags_are_removed_from_the_answer_but_the_prose_stays() -> None:
    text = 'Riverside greases bearings on Tuesday. <source n="1" source="file:///x/y.md"> [1] </source>'
    cleaned = clean_answer(text)
    assert "<source" not in cleaned and "</source" not in cleaned and "file://" not in cleaned
    assert cleaned.startswith("Riverside greases bearings on Tuesday.") and "[1]" in cleaned


def test_the_square_bracket_form_of_a_source_header_is_removed_with_its_path() -> None:
    """QA's g36: the answer started with ``[source n="3" source="file:///.../guide.md"]``."""
    cleaned = clean_answer(f'[source n="3" source="{SOURCE}"] The crew greases on Tuesday [1].')
    assert cleaned == "The crew greases on Tuesday [1]."


def test_the_sources_wrapper_tags_are_removed_too() -> None:
    assert clean_answer("<sources> Four rings [1]. </sources>") == "Four rings [1]."


TIGHT = ("file:///opt/data/projects/qa/corpus/pump_station_riverside_guide.md", "file:///tmp/x/y.txt")


@pytest.mark.parametrize(
    "leak",
    [
        "see file:///home/someone/notes.txt for details",
        f"it is in {SOURCE}",
        "it is in /opt/data/projects/qa/corpus/pump_station_riverside_guide.md",
        "it is in /opt/data/projects/qa/corpus/pump_station_riverside_guide.md (p. 3)",
        "it is in /tmp/x/y.txt.",
        "Path:/tmp/x/y.txt",
    ],
)
def test_the_paths_of_the_given_sources_are_removed(leak: str) -> None:
    cleaned = clean_answer(f"The answer is 70. {leak} Done [1].", sources=TIGHT)
    assert "file://" not in cleaned and "/opt/data" not in cleaned and "/home/" not in cleaned and "/tmp/" not in cleaned
    assert "The answer is 70." in cleaned and "Done [1]." in cleaned


def test_a_path_at_the_end_of_a_sentence_keeps_the_full_stop() -> None:
    assert clean_answer("Look in /opt/data/x/doc0.txt.", sources=["file:///opt/data/x/doc0.txt"]) == "Look in ."


def test_a_url_route_is_not_mistaken_for_a_local_path() -> None:
    """Review: 'GET /v1/orders returns 200 [1].' became 'GET returns 200 [1].'"""
    text = "GET /v1/orders returns 200 [1]. POST /v1/orders/42/cancel needs auth [2]."
    assert clean_answer(text) == text
    assert clean_answer(text, sources=TIGHT) == text


def test_a_path_glued_to_a_label_is_removed_when_it_is_a_given_source() -> None:
    """Review: 'Path:/home/anna/notes.txt [1]' kept the whole local path."""
    assert clean_answer("Path:/home/anna/notes.txt [1]", sources=["file:///home/anna/notes.txt"]) == "Path: [1]"


def test_a_path_that_is_not_a_given_source_is_left_alone() -> None:
    text = "See /home/other/notes.txt and /var/log/app.log [1]."
    assert clean_answer(text, sources=["file:///home/anna/notes.txt"]) == text


def test_the_decoded_and_the_encoded_form_of_a_source_path_are_both_removed() -> None:
    sources = ["file:///home/anna/my%20notes.txt"]
    cleaned = clean_answer("In /home/anna/my notes.txt and /home/anna/my%20notes.txt both [1].", sources=sources)
    assert cleaned == "In and both [1]."


def test_a_source_path_inside_a_longer_path_is_not_cut_out_of_it() -> None:
    text = "See /opt/data/x/doc0.txt and /doc0.txt.bak [1]."
    assert clean_answer(text, sources=["file:///doc0.txt"]) == text


def test_sources_that_are_not_file_uris_add_nothing_to_remove() -> None:
    text = "From hf://org/data/row-3 and Pump Guide [1]."
    assert clean_answer(text, sources=["hf://org/data/row-3", "Pump Guide", ""]) == text


def test_a_malformed_file_uri_among_the_sources_is_ignored() -> None:
    text = "See /home/anna/notes.txt [1]."
    assert clean_answer(text, sources=["file://[::1", "file:///home/anna/notes.txt"]) == "See [1]."


def test_ordinary_text_with_slashes_survives() -> None:
    text = "Use and/or a 1/2 inch wrench; the ratio is 3/4 [1]. Dates: 12/31. The pump (in/out) runs."
    assert clean_answer(text) == text
    assert clean_answer(text, sources=TIGHT) == text


def test_cleaning_collapses_the_blank_space_it_leaves_behind() -> None:
    cleaned = clean_answer('Answer  <source n="1">  here\n\n\n\nmore')
    assert "  " not in cleaned and "\n\n\n" not in cleaned


def test_cleaning_never_fails_on_hostile_input() -> None:
    for text in (
        "<" * 5000,
        "[" * 5000,
        "/" * 5000,
        "<source " * 2000,
        "file://" * 2000,
        "\x00<source>\x00",
        "< " * 5000,
        "</ " * 3000,
        "[ " * 5000,
        "/a" * 5000,
        "/" + "a" * 20_000,
    ):
        assert isinstance(clean_answer(text, sources=["file:///a", "file:///" + "a" * 50]), str)


@pytest.mark.parametrize("opener", ["<", "[", "</", "[/"])
def test_a_long_run_of_spaces_after_an_opener_takes_linear_time(opener: str) -> None:
    """Review: two whitespace runs around the optional slash could split the same spaces many ways (quadratic):
    0.07, 0.31 and 1.38 CPU seconds at 4,000, 8,000 and 16,000 spaces blocked the event loop."""
    text = opener + " " * 16_000 + "!"
    started = time.process_time()
    assert clean_answer(text) == text
    assert time.process_time() - started < 0.5


def test_spaced_tags_are_still_removed() -> None:
    assert clean_answer("a < / source > b < sources n=1 > c [ / source ] d") == "a b c d"


async def test_raw_source_tags_and_local_paths_never_reach_the_answer() -> None:
    """The model copied the header of a source into its answer; it carried a file path."""
    leak = 'The crew greases on Tuesday. <source n="1" source="file:///doc0.txt"> [1] </source> See /doc0.txt.'
    result = await ask(make_deps(synth=ScriptedChatModel(script=[leak])))
    assert result.status == "answered" and result.answer == "The crew greases on Tuesday. [1] See ."
    assert "file://" not in result.answer and "<source" not in result.answer
    assert result.citations and result.citations[0].source.startswith("file:///doc")  # paths belong in citations


async def test_a_route_in_the_answer_is_kept_by_the_synthesizer() -> None:
    reply = "GET /v1/orders returns 200 [1]."
    result = await ask(make_deps(synth=ScriptedChatModel(script=[reply])))
    assert result.status == "answered" and result.answer == reply


async def test_an_answer_that_is_only_a_leaked_source_header_is_not_an_answer() -> None:
    result = await ask(make_deps(synth=ScriptedChatModel(script=['[source n="1" source="file:///doc0.txt"] [1]'])))
    assert result.status == "insufficient_evidence" and result.answer == ABSTAIN
