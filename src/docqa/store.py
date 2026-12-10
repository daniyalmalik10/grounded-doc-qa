"""Persistence for documents, chunks and their embeddings (SQLAlchemy Core; SQLite or PostgreSQL).

The database is the source of truth; the search indexes are rebuilt from it at startup.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    event,
    func,
    insert,
    select,
)
from sqlalchemy.engine import Engine

from docqa.models import Chunk
from docqa.retrieval.vector import Vector

metadata = MetaData()

documents = Table(
    "documents",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("filename", String(255), nullable=False),
    Column("sha256", String(64), nullable=False, unique=True),
    Column("size_bytes", Integer, nullable=False),
    Column("locations", Integer, nullable=False),  # pages or sections
    Column("embedder", String(128), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

chunks = Table(
    "chunks",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("document_id", String(32), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("ordinal", Integer, nullable=False),
    Column("text", Text, nullable=False),
    Column("page", Integer),
    Column("section", String(512)),
    Column("embedding", LargeBinary, nullable=False),  # float32 bytes
)


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    id: str
    filename: str
    sha256: str
    size_bytes: int
    locations: int
    chunk_count: int
    embedder: str
    created_at: datetime


class Store:
    def __init__(self, database_url: str) -> None:
        self.engine: Engine = create_engine(database_url)
        if self.engine.dialect.name == "sqlite":
            event.listen(self.engine, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys=ON"))
        metadata.create_all(self.engine)

    def find_by_hash(self, sha256: str) -> DocumentRecord | None:
        return next(iter(self.list_documents(sha256=sha256)), None)

    def add_document(
        self,
        *,
        document_id: str,
        filename: str,
        sha256: str,
        size_bytes: int,
        locations: int,
        embedder: str,
        doc_chunks: list[Chunk],
        vectors: Vector,
    ) -> DocumentRecord:
        now = datetime.now(UTC)
        with self.engine.begin() as conn:
            conn.execute(
                insert(documents).values(
                    id=document_id,
                    filename=filename,
                    sha256=sha256,
                    size_bytes=size_bytes,
                    locations=locations,
                    embedder=embedder,
                    created_at=now,
                )
            )
            if doc_chunks:
                conn.execute(
                    insert(chunks),
                    [
                        {
                            "id": c.id,
                            "document_id": document_id,
                            "ordinal": c.ordinal,
                            "text": c.text,
                            "page": c.page,
                            "section": c.section,
                            "embedding": np.asarray(v, dtype=np.float32).tobytes(),
                        }
                        for c, v in zip(doc_chunks, vectors, strict=True)
                    ],
                )
        return DocumentRecord(document_id, filename, sha256, size_bytes, locations, len(doc_chunks), embedder, now)

    def list_documents(self, *, sha256: str | None = None) -> list[DocumentRecord]:
        counts = select(chunks.c.document_id, func.count().label("n")).group_by(chunks.c.document_id).subquery()
        query = (
            select(documents, func.coalesce(counts.c.n, 0).label("n"))
            .outerjoin(counts, counts.c.document_id == documents.c.id)
            .order_by(documents.c.created_at)
        )
        if sha256 is not None:
            query = query.where(documents.c.sha256 == sha256)
        with self.engine.connect() as conn:
            return [
                DocumentRecord(
                    r.id, r.filename, r.sha256, r.size_bytes, r.locations, r.n, r.embedder, _aware(r.created_at)
                )
                for r in conn.execute(query)
            ]

    def delete_document(self, document_id: str) -> bool:
        with self.engine.begin() as conn:
            conn.execute(delete(chunks).where(chunks.c.document_id == document_id))
            return conn.execute(delete(documents).where(documents.c.id == document_id)).rowcount > 0

    def iter_chunks(self) -> Iterator[tuple[Chunk, Vector, str]]:
        """Every chunk with its embedding and the name of the embedder that produced it."""
        query = (
            select(chunks, documents.c.filename, documents.c.embedder)
            .join(documents, documents.c.id == chunks.c.document_id)
            .order_by(chunks.c.document_id, chunks.c.ordinal)
        )
        with self.engine.connect() as conn:
            for r in conn.execute(query):
                chunk = Chunk(r.id, r.document_id, r.filename, r.ordinal, r.text, r.page, r.section)
                yield chunk, np.frombuffer(r.embedding, dtype=np.float32), r.embedder


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)
