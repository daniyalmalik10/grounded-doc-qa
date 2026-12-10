import json

import pytest

from docqa.generation import (
    NOT_FOUND,
    ExtractiveGenerator,
    LLMGenerator,
    build_prompt,
    quote_supported,
    supporting_span,
)
from docqa.llm.base import LLMError, LLMUnavailable
from tests.conftest import FakeLLM, scored

SOURCES = scored(
    "Full-time employees receive 28 days of paid annual leave per calendar year.",
    "Contractors engaged for more than six months receive 20 days of leave.",
)


def reply(answer: str, citations: list[tuple[int, str]], answerable: bool = True) -> str:
    return json.dumps(
        {"answerable": answerable, "answer": answer, "citations": [{"source": s, "quote": q} for s, q in citations]}
    )


def test_valid_citations_are_kept_and_mapped_to_chunks() -> None:
    llm = FakeLLM(reply("Employees get 28 days [1].", [(1, "receive 28 days of paid annual leave")]))
    draft = LLMGenerator(llm).generate("leave?", SOURCES)
    assert draft.answerable
    assert draft.text == "Employees get 28 days [1]."
    assert [(c.marker, c.chunk.page) for c in draft.citations] == [(1, 1)]
    assert draft.usage is not None
    assert draft.usage.input_tokens == 10


def test_fabricated_quote_is_dropped_with_its_marker() -> None:
    llm = FakeLLM(
        reply(
            "Employees get 28 days [1]. Contractors get 25 days [2].",
            [(1, "receive 28 days of paid annual leave"), (2, "contractors receive 25 days of leave")],
        )
    )
    draft = LLMGenerator(llm).generate("leave?", SOURCES)
    assert [c.marker for c in draft.citations] == [1]
    assert "[2]" not in draft.text


def test_answer_without_any_verifiable_citation_is_refused() -> None:
    llm = FakeLLM(reply("Employees get 30 days [1].", [(1, "employees receive 30 days off")]))
    draft = LLMGenerator(llm).generate("leave?", SOURCES)
    assert not draft.answerable
    assert draft.text == NOT_FOUND


def test_citation_to_a_missing_source_is_dropped() -> None:
    llm = FakeLLM(reply("x [7].", [(7, "anything at all here")]))
    assert not LLMGenerator(llm).generate("q", SOURCES).answerable


def test_model_saying_unanswerable_is_respected() -> None:
    draft = LLMGenerator(FakeLLM(reply("", [], answerable=False))).generate("q", SOURCES)
    assert not draft.answerable


def test_json_inside_code_fence_is_accepted() -> None:
    raw = "```json\n" + reply("28 days [1].", [(1, "28 days of paid annual leave")]) + "\n```"
    assert LLMGenerator(FakeLLM(raw)).generate("q", SOURCES).answerable


def test_malformed_output_raises() -> None:
    with pytest.raises(LLMError):
        LLMGenerator(FakeLLM("sorry, no json")).generate("q", SOURCES)


def test_unavailable_llm_falls_back_to_extractive() -> None:
    draft = LLMGenerator(FakeLLM(LLMUnavailable("down")), fallback=ExtractiveGenerator()).generate(
        "How many days of annual leave do employees receive?", SOURCES
    )
    assert draft.answerable
    assert draft.usage is not None
    assert draft.usage.provider == "extractive"


def test_prompt_marks_sources_as_data() -> None:
    prompt = build_prompt("q?", SOURCES)
    assert '<source id="1" location="doc.pdf, p. 1">' in prompt
    assert prompt.endswith("Question: q?")


def test_quote_matching_ignores_case_punctuation_and_spacing() -> None:
    assert quote_supported("RECEIVE 28 days, of paid", SOURCES[0].chunk.text)
    assert not quote_supported("28", SOURCES[0].chunk.text)  # too short to prove anything


def test_extractive_answer_cites_the_best_sentence() -> None:
    draft = ExtractiveGenerator().generate("How many days of leave do contractors receive?", SOURCES)
    assert draft.citations[0].marker == 2


def test_extractive_refuses_without_overlap() -> None:
    assert not ExtractiveGenerator().generate("capital of Australia", SOURCES).answerable


def test_grouped_markers_are_split_and_verified() -> None:
    # Found by the evaluation: Gemini wrote "[1, 2]", which the verifier used to ignore, so a
    # correct answer was refused.
    llm = FakeLLM(
        reply(
            "Employees get 28 days and contractors 20 [1, 2].",
            [(1, "receive 28 days of paid annual leave"), (2, "receive 20 days of leave")],
        )
    )
    draft = LLMGenerator(llm).generate("leave?", SOURCES)
    assert draft.answerable
    assert draft.text == "Employees get 28 days and contractors 20 [1][2]."
    assert [c.marker for c in draft.citations] == [1, 2]


def test_loose_quote_is_replaced_by_the_matching_source_text() -> None:
    text = SOURCES[0].chunk.text
    assert supporting_span("full-time staff receive 28 days of paid annual leave", text) == (
        "Full-time employees receive 28 days of paid annual leave"
    )
    llm = FakeLLM(reply("Employees get 28 days [1].", [(1, "full-time staff receive 28 days of paid annual leave")]))
    draft = LLMGenerator(llm).generate("leave?", SOURCES)
    assert draft.answerable
    assert draft.citations[0].quote == "Full-time employees receive 28 days of paid annual leave"


def test_loose_quote_must_keep_every_number() -> None:
    text = SOURCES[0].chunk.text
    assert supporting_span("employees receive 30 days of paid annual leave", text) is None
    assert supporting_span("yearly leave", text) is None  # too short to match loosely
    assert supporting_span("the office closes early on fridays in summer", text) is None
