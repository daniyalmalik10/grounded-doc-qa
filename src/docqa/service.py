"""Application service: the one place that wires ingestion, retrieval and generation together.

The API, the CLI and the evaluation harness all go through ``DocQAService``, so what is evaluated
is exactly what is served.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from docqa.config import Settings
from docqa.embeddings import Embedder, build_embedder
from docqa.generation import NOT_FOUND, ExtractiveGenerator, Generator, LLMGenerator
from docqa.ingestion.chunking import chunk_pages
from docqa.ingestion.loaders import load
from docqa.llm.chain import build_llm
from docqa.models import Answer
from docqa.retrieval.hybrid import HybridRetriever, Mode, RetrievalResult, index_text
from docqa.retrieval.rerank import CrossEncoderReranker, LLMReranker, Reranker
from docqa.retrieval.text import tokenize
from docqa.store import DocumentRecord, Store

log = logging.getLogger(__name__)


class EmbedderMismatch(RuntimeError):
    """Stored embeddings were made by a different embedder than the one configured now."""


@dataclass(frozen=True, slots=True)
class IngestResult:
    document: DocumentRecord
    duplicate: bool


class DocQAService:
    def __init__(
        self,
        settings: Settings,
        *,
        store: Store | None = None,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        if store is None and (path := settings.sqlite_path) is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.store = store or Store(settings.database_url)
        self.embedder = embedder or build_embedder(settings)
        llm = build_llm(settings)
        extractive = ExtractiveGenerator()
        # The word-overlap refusal gate is only needed when there is no model to judge relevance.
        self.lexical_gate = generator is None and llm is None
        self.generator = generator or (LLMGenerator(llm, fallback=extractive) if llm else extractive)
        if reranker is None and settings.reranker == "cross-encoder":
            reranker = CrossEncoderReranker(settings.cross_encoder_model)
        elif reranker is None and settings.reranker == "llm" and llm is not None:
            reranker = LLMReranker(llm)
        self.retriever = HybridRetriever(
            self.embedder, reranker, candidates=settings.candidates_per_retriever, rrf_k=settings.rrf_k
        )
        self._lock = threading.Lock()  # the in-memory indexes are not safe for concurrent writes
        self._load_index()

    def _load_index(self) -> None:
        rows = list(self.store.iter_chunks())
        stale = {name for _, _, name in rows if name != self.embedder.name}
        if stale:
            raise EmbedderMismatch(
                f"stored chunks were embedded with {sorted(stale)} but the configured embedder is "
                f"{self.embedder.name}; re-ingest with `docqa reindex` or switch DOCQA_EMBEDDER back"
            )
        if rows:
            self.retriever.add([c for c, _, _ in rows], np.vstack([v for _, v, _ in rows]))
        log.info("index loaded: %d chunks from %d documents", len(rows), len(self.store.list_documents()))

    # --- documents ---------------------------------------------------------------------------

    def ingest(self, filename: str, data: bytes) -> IngestResult:
        sha256 = hashlib.sha256(data).hexdigest()
        if existing := self.store.find_by_hash(sha256):
            return IngestResult(existing, duplicate=True)
        pages = load(filename, data)
        document_id = uuid.uuid4().hex
        doc_chunks = chunk_pages(
            pages,
            document_id=document_id,
            filename=filename,
            size=self.settings.chunk_words,
            overlap=self.settings.chunk_overlap_words,
        )
        vectors = self.embedder.embed([index_text(c) for c in doc_chunks], "document")
        with self._lock:
            record = self.store.add_document(
                document_id=document_id,
                filename=filename,
                sha256=sha256,
                size_bytes=len(data),
                locations=len(pages),
                embedder=self.embedder.name,
                doc_chunks=doc_chunks,
                vectors=vectors,
            )
            self.retriever.add(doc_chunks, vectors)
        log.info("ingested %s: %d locations, %d chunks", filename, len(pages), len(doc_chunks))
        return IngestResult(record, duplicate=False)

    def seed(self, directory: Path) -> None:
        """Ingest every supported file in ``directory`` if the store is empty (demo start-up)."""
        if self.store.list_documents():
            return
        for path in sorted(directory.iterdir()):
            if path.is_file():
                try:
                    self.ingest(path.name, path.read_bytes())
                except ValueError as exc:
                    log.warning("seed: skipped %s: %s", path.name, exc)

    def list_documents(self) -> list[DocumentRecord]:
        return self.store.list_documents()

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            deleted = self.store.delete_document(document_id)
            if deleted:
                self.retriever.remove_document(document_id)
        return deleted

    # --- questions ---------------------------------------------------------------------------

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        mode: Mode = "hybrid",
        document_ids: set[str] | None = None,
        rerank: bool = True,
    ) -> RetrievalResult:
        return self.retriever.search(
            question, top_k or self.settings.top_k, mode=mode, document_ids=document_ids, rerank=rerank
        )

    def ask(self, question: str, *, top_k: int | None = None, document_ids: set[str] | None = None) -> Answer:
        timings: dict[str, float] = {}
        start = time.perf_counter()
        result = self.retrieve(question, top_k=top_k, document_ids=document_ids)
        timings["retrieval"] = _ms_since(start)

        if not result.hits or (self.lexical_gate and _term_coverage(question, result) < self.settings.min_relevance):
            # Offline answering only: nothing in the documents is even lexically close, so refuse.
            # With an LLM the model decides instead; a word-overlap check wrongly refused misspelled
            # or vague questions ("What is the Excersice for?").
            return Answer(question, NOT_FOUND, [], False, result.hits, None, timings)

        start = time.perf_counter()
        draft = self.generator.generate(question, result.hits)
        timings["generation"] = _ms_since(start)
        return Answer(question, draft.text, draft.citations, draft.answerable, result.hits, draft.usage, timings)


def _term_coverage(question: str, result: RetrievalResult) -> float:
    """Share of the question's content words that appear anywhere in the retrieved chunks."""
    terms = set(tokenize(question))
    if not terms:
        return 0.0
    found: set[str] = set()
    for hit in result.hits:
        found |= terms & set(tokenize(index_text(hit.chunk)))
    return len(found) / len(terms)


def _ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
