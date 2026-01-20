"""Hybrid retriever: BM25 and vector search in parallel, fused with RRF, optionally reranked."""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal

from docqa.embeddings import Embedder, EmbeddingError
from docqa.models import Chunk, ScoredChunk
from docqa.retrieval.bm25 import BM25Index
from docqa.retrieval.fusion import reciprocal_rank_fusion
from docqa.retrieval.rerank import Reranker
from docqa.retrieval.vector import Vector, VectorIndex

Mode = Literal["bm25", "vector", "hybrid"]
log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    hits: list[ScoredChunk]
    # Best raw evidence for the question; used to refuse questions the documents cannot answer.
    max_bm25: float
    max_cosine: float


class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidates: int = 30,
        rrf_k: int = 60,
    ) -> None:
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.bm25 = BM25Index()
        self.vectors = VectorIndex(embedder.dim)
        self.chunks: dict[str, Chunk] = {}
        # Repeated questions (and evaluation ablations) should not pay for the same query embedding twice.
        self._query_cache: OrderedDict[str, Vector] = OrderedDict()

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: Vector) -> None:
        for chunk in chunks:
            self.chunks[chunk.id] = chunk
            self.bm25.add(chunk.id, index_text(chunk))
        self.vectors.add([c.id for c in chunks], vectors)

    def remove_document(self, document_id: str) -> None:
        ids = {cid for cid, c in self.chunks.items() if c.document_id == document_id}
        for cid in ids:
            self.bm25.remove(cid)
            del self.chunks[cid]
        self.vectors.remove(ids)

    def _embed_query(self, question: str) -> Vector:
        if (cached := self._query_cache.get(question)) is not None:
            self._query_cache.move_to_end(question)
            return cached
        vector: Vector = self.embedder.embed([question], "query")[0]
        self._query_cache[question] = vector
        if len(self._query_cache) > QUERY_CACHE_SIZE:
            self._query_cache.popitem(last=False)
        return vector

    def search(
        self,
        question: str,
        top_k: int,
        *,
        mode: Mode = "hybrid",
        document_ids: set[str] | None = None,
        rerank: bool = True,
    ) -> RetrievalResult:
        allowed = None
        if document_ids is not None:
            allowed = {cid for cid, c in self.chunks.items() if c.document_id in document_ids}

        rankings: dict[str, list[tuple[str, float]]] = {}
        if mode in ("bm25", "hybrid"):
            rankings["bm25"] = self.bm25.search(question, self.candidates, allowed)
        if mode in ("vector", "hybrid"):
            try:
                query_vec = self._embed_query(question)
                rankings["vector"] = self.vectors.search(query_vec, self.candidates, allowed)
            except EmbeddingError:
                if mode == "vector":
                    raise
                # Degrade to keyword search rather than fail the question (e.g. embedding quota used up).
                log.warning("query embedding failed; answering with BM25 only", exc_info=True)
                rankings.pop("vector", None)

        signal_scores = {name: dict(ranking) for name, ranking in rankings.items()}
        fused = reciprocal_rank_fusion(rankings, self.rrf_k) if mode == "hybrid" else rankings[mode]
        candidates = [
            ScoredChunk(
                chunk=self.chunks[cid],
                score=score,
                signals={name: scores[cid] for name, scores in signal_scores.items() if cid in scores},
            )
            for cid, score in fused
        ]
        if rerank and self.reranker is not None:
            candidates = self.reranker.rerank(question, candidates)
        return RetrievalResult(
            hits=candidates[:top_k],
            max_bm25=max((s for _, s in rankings.get("bm25", [])), default=0.0),
            max_cosine=max((s for _, s in rankings.get("vector", [])), default=0.0),
        )


QUERY_CACHE_SIZE = 1024


def index_text(chunk: Chunk) -> str:
    """Index the heading with the text: questions often use the section's vocabulary."""
    return f"{chunk.section}\n{chunk.text}" if chunk.section else chunk.text
