import numpy as np

from docqa.embeddings import HashingEmbedder, Purpose
from docqa.retrieval.bm25 import BM25Index, edit_distance
from docqa.retrieval.fusion import reciprocal_rank_fusion
from docqa.retrieval.hybrid import HybridRetriever
from docqa.retrieval.text import tokenize
from docqa.retrieval.vector import Vector, VectorIndex
from tests.conftest import chunk

DOCS = {
    "leave": "Full-time employees receive 28 days of paid annual leave.",
    "travel": "Train travel is booked in second class for short trips.",
    "hotel": "The nightly hotel limit is 130 euros in Germany.",
}


def test_tokenize_drops_stop_words_and_stems_plurals() -> None:
    assert tokenize("The policies of the days") == ["polici", "day"]


def test_bm25_ranks_the_matching_document_first() -> None:
    index = BM25Index()
    for cid, text in DOCS.items():
        index.add(cid, text)
    assert index.search("how many days of annual leave", 3)[0][0] == "leave"


def test_bm25_matches_misspelled_query_terms() -> None:
    index = BM25Index()
    for cid, text in DOCS.items():
        index.add(cid, text)
    index.add("exercise", "Bonus Exercise 1: estimate the energy used per shower.")
    assert index.search("what is the excersice for?", 3)[0][0] == "exercise"
    assert index.search("anual leav", 3)[0][0] == "leave"
    # Known words and words far from anything indexed are left as they are.
    assert index.correct("hotel") == "hotel"
    assert index.correct("tran") == "train"
    assert index.correct("at") == "at"
    assert index.correct("zebra") == "zebra"


def test_edit_distance_counts_adjacent_swaps_once() -> None:
    assert edit_distance("leave", "leave", 2) == 0
    assert edit_distance("laeve", "leave", 2) == 1
    assert edit_distance("excercise", "exercise", 3) == 1
    assert edit_distance("abcdef", "uvwxyz", 2) == 3


def test_bm25_remove_and_filter() -> None:
    index = BM25Index()
    for cid, text in DOCS.items():
        index.add(cid, text)
    index.remove("leave")
    assert all(cid != "leave" for cid, _ in index.search("annual leave", 3))
    assert index.search("hotel limit", 3, allowed={"travel"}) == []
    assert len(index) == 2


def test_vector_index_search_remove_and_filter() -> None:
    index = VectorIndex(dim=2)
    index.add(["a", "b", "c"], np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32))
    assert [cid for cid, _ in index.search(np.array([1, 0.1], dtype=np.float32), 2)] == ["a", "c"]
    index.remove({"a"})
    assert index.search(np.array([1, 0], dtype=np.float32), 1)[0][0] == "c"
    assert [cid for cid, _ in index.search(np.array([1, 0], dtype=np.float32), 5, allowed={"b"})] == ["b"]


def test_rrf_rewards_agreement_between_rankers() -> None:
    fused = reciprocal_rank_fusion({"x": [("a", 9), ("b", 5)], "y": [("b", 0.9), ("c", 0.8)]})
    assert fused[0][0] == "b"


def test_hybrid_search_filters_by_document_and_reports_signals() -> None:
    embedder = HashingEmbedder(dim=256)
    retriever = HybridRetriever(embedder)
    chunks = [chunk(text, i, document_id=f"d{i}") for i, text in enumerate(DOCS.values())]
    retriever.add(chunks, embedder.embed([c.text for c in chunks], "document"))

    result = retriever.search("annual leave days", 2)
    assert result.hits[0].chunk.text == DOCS["leave"]
    assert set(result.hits[0].signals) == {"bm25", "vector"}

    only_hotel = retriever.search("annual leave days", 2, document_ids={"d2"})
    assert {h.chunk.document_id for h in only_hotel.hits} <= {"d2"}

    retriever.remove_document("d0")
    assert all(h.chunk.document_id != "d0" for h in retriever.search("annual leave", 3).hits)


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    e = HashingEmbedder(dim=64)
    a, b = e.embed(["annual leave"], "query"), e.embed(["annual leave"], "query")
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a[0]), 1.0)


def test_query_embeddings_are_cached() -> None:
    class Counting(HashingEmbedder):
        calls = 0

        def embed(self, texts: list[str], purpose: Purpose = "document") -> Vector:
            if purpose == "query":
                Counting.calls += 1
            return super().embed(texts, purpose)

    embedder = Counting(dim=64)
    retriever = HybridRetriever(embedder)
    c = chunk("annual leave")
    retriever.add([c], embedder.embed([c.text], "document"))
    retriever.search("leave", 1)
    retriever.search("leave", 1, mode="vector")
    assert Counting.calls == 1
