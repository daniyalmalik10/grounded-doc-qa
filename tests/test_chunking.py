import pytest

from docqa.ingestion.chunking import chunk_pages, split_sentences
from docqa.models import PageText


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n)) + "."


def test_chunks_never_cross_pages() -> None:
    pages = [PageText("Short page one.", page=1), PageText("Short page two.", page=2)]
    chunks = chunk_pages(pages, document_id="d", filename="f.pdf", size=100, overlap=10)
    assert [(c.page, c.text) for c in chunks] == [(1, "Short page one."), (2, "Short page two.")]


def test_long_page_is_split_with_sentence_overlap() -> None:
    text = " ".join(words(30, f"s{i}_") for i in range(6))  # six 30-word sentences
    chunks = chunk_pages([PageText(text, page=1)], document_id="d", filename="f", size=70, overlap=30)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 70 for c in chunks)
    # the last sentence of one chunk starts the next one
    assert chunks[0].text.split(". ")[-1].rstrip(".") in chunks[1].text


def test_oversized_sentence_is_hard_split() -> None:
    chunks = chunk_pages([PageText(words(250))], document_id="d", filename="f", size=100, overlap=20)
    assert [len(c.text.split()) for c in chunks] == [100, 100, 90]


def test_ids_are_stable_and_ordinals_sequential() -> None:
    pages = [PageText("A. B.", page=1), PageText("C.", page=2)]
    a = chunk_pages(pages, document_id="d", filename="f")
    b = chunk_pages(pages, document_id="d", filename="f")
    assert [c.id for c in a] == [c.id for c in b]
    assert [c.ordinal for c in a] == list(range(len(a)))


def test_overlap_must_be_smaller_than_size() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_pages([], document_id="d", filename="f", size=10, overlap=10)


def test_split_sentences_joins_wrapped_lines_but_keeps_headings_apart() -> None:
    text = (
        "Annual leave\n"
        "Full-time employees receive twenty-eight days of paid annual leave per calendar\n"
        "year. Two!\n\nThree"
    )
    assert split_sentences(text) == [
        "Annual leave",
        "Full-time employees receive twenty-eight days of paid annual leave per calendar year.",
        "Two!",
        "Three",
    ]


def test_split_sentences_respects_abbreviations() -> None:
    assert split_sentences("Ask the officer, Dr. Vogt, first. Then wait.") == [
        "Ask the officer, Dr. Vogt, first.",
        "Then wait.",
    ]
