from collections.abc import Callable
from pathlib import Path

import pytest

from docqa.config import Settings
from docqa.embeddings import HashingEmbedder
from docqa.generation import NOT_FOUND
from docqa.service import DocQAService, EmbedderMismatch
from tests.conftest import make_pdf

HANDBOOK = make_pdf(
    [
        "Welcome to the company. This handbook applies to permanent employees.",
        "Full-time employees receive 28 days of paid annual leave per calendar year.",
    ]
)


def test_ingest_ask_and_cite_page(make_service: Callable[..., DocQAService]) -> None:
    svc = make_service()
    result = svc.ingest("handbook.pdf", HANDBOOK)
    assert not result.duplicate
    assert result.document.locations == 2

    answer = svc.ask("How many days of annual leave do employees receive?")
    assert answer.answerable
    assert "28 days" in answer.text
    assert answer.citations[0].chunk.location == "handbook.pdf, p. 2"
    assert "retrieval" in answer.latency_ms


def test_duplicate_upload_is_not_reindexed(make_service: Callable[..., DocQAService]) -> None:
    svc = make_service()
    first = svc.ingest("handbook.pdf", HANDBOOK)
    second = svc.ingest("copy.pdf", HANDBOOK)
    assert second.duplicate
    assert second.document.id == first.document.id
    assert len(svc.list_documents()) == 1


def test_delete_removes_from_store_and_index(make_service: Callable[..., DocQAService]) -> None:
    svc = make_service()
    doc = svc.ingest("handbook.pdf", HANDBOOK).document
    assert svc.delete_document(doc.id)
    assert not svc.delete_document(doc.id)
    assert len(svc.retriever) == 0
    assert svc.ask("annual leave days").text == NOT_FOUND


def test_index_is_rebuilt_from_the_database(make_service: Callable[..., DocQAService]) -> None:
    make_service().ingest("handbook.pdf", HANDBOOK)
    restarted = make_service()
    assert len(restarted.retriever) == 2
    assert restarted.ask("How many days of annual leave?").answerable


def test_changing_embedder_requires_reindex(settings: Settings, make_service: Callable[..., DocQAService]) -> None:
    make_service().ingest("handbook.pdf", HANDBOOK)
    with pytest.raises(EmbedderMismatch):
        DocQAService(settings, embedder=HashingEmbedder(dim=64))


def test_off_topic_question_is_refused_without_generation(make_service: Callable[..., DocQAService]) -> None:
    class Exploding:
        def generate(self, *_: object) -> None:
            raise AssertionError("generator must not be called")

    svc = make_service(generator=Exploding())
    svc.lexical_gate = True  # as in offline mode
    svc.ingest("handbook.pdf", HANDBOOK)
    answer = svc.ask("What is the capital of Australia?")
    assert not answer.answerable
    assert answer.usage is None


def test_question_scoped_to_documents(make_service: Callable[..., DocQAService]) -> None:
    svc = make_service()
    svc.ingest("handbook.pdf", HANDBOOK)
    other = svc.ingest("notes.md", b"# Notes\nThe office is closed on public holidays.").document
    answer = svc.ask("annual leave days", document_ids={other.id})
    assert all(h.chunk.document_id == other.id for h in answer.sources)


def test_seed_loads_files_only_into_an_empty_store(make_service: Callable[..., DocQAService], tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "notes.md").write_text("# Notes\nThe office closes at 18:00.")
    (seed / "skip.exe").write_bytes(b"MZ")
    svc = make_service()
    svc.seed(seed)
    svc.seed(seed)
    assert [d.filename for d in svc.list_documents()] == ["notes.md"]


def test_hybrid_search_survives_an_embedding_outage(make_service: Callable[..., DocQAService]) -> None:
    from docqa.embeddings import EmbeddingError

    svc = make_service()
    svc.ingest("handbook.pdf", HANDBOOK)

    def broken(texts: list[str], purpose: str = "query") -> None:
        raise EmbeddingError("quota")

    svc.retriever._query_cache.clear()
    svc.embedder.embed = broken  # type: ignore[method-assign,assignment]
    result = svc.retrieve("annual leave days")
    assert result.hits
    assert all("vector" not in h.signals for h in result.hits)
    with pytest.raises(EmbeddingError):
        svc.retrieve("annual leave days", mode="vector")


def test_with_an_llm_misspelled_questions_reach_the_model(settings: Settings) -> None:
    # Regression: "What is the Excersice for?" shares no word with the document, and the
    # word-overlap gate refused it before the model could read the passages.
    from docqa.generation import Draft

    class Recording:
        def __init__(self) -> None:
            self.questions: list[str] = []

        def generate(self, question: str, sources: object) -> Draft:
            self.questions.append(question)
            return Draft("It practises regression [1].", [], True, None)

    recorder = Recording()
    svc = DocQAService(settings.model_copy(update={"llm": "ollama"}), generator=recorder)
    svc.ingest("sheet.md", b"# Exercise 1\nIn this exercise you practise linear regression.")
    svc.ask("What is the Excersice for?")
    assert recorder.questions == ["What is the Excersice for?"]


def test_lexical_gate_is_on_only_without_an_llm(settings: Settings) -> None:
    assert DocQAService(settings).lexical_gate
    assert not DocQAService(settings.model_copy(update={"llm": "ollama"})).lexical_gate
