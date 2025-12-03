"""Request and response models: the public HTTP contract, kept apart from domain objects."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime

from pydantic import BaseModel, Field

from docqa.models import Answer
from docqa.store import DocumentRecord


class DocumentOut(BaseModel):
    id: str
    filename: str
    size_bytes: int
    locations: int = Field(description="Pages (PDF) or sections (DOCX, Markdown)")
    chunks: int
    created_at: datetime

    @classmethod
    def of(cls, d: DocumentRecord) -> DocumentOut:
        return cls(
            id=d.id,
            filename=d.filename,
            size_bytes=d.size_bytes,
            locations=d.locations,
            chunks=d.chunk_count,
            created_at=d.created_at,
        )


class UploadOut(BaseModel):
    document: DocumentOut
    duplicate: bool = Field(description="True if the same file was uploaded before; nothing was re-indexed")


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    document_ids: list[str] | None = Field(default=None, description="Limit the search to these documents")
    top_k: int | None = Field(default=None, ge=1, le=20)


class CitationOut(BaseModel):
    marker: int
    document_id: str
    filename: str
    page: int | None
    section: str | None
    location: str
    quote: str


class SourceOut(BaseModel):
    chunk_id: str
    location: str
    score: float
    signals: dict[str, float]
    text: str


class UsageOut(BaseModel):
    provider: str
    model: str
    input_tokens: int
    output_tokens: int


class AnswerOut(BaseModel):
    question: str
    answer: str
    answerable: bool
    citations: list[CitationOut]
    sources: list[SourceOut]
    usage: UsageOut | None
    latency_ms: dict[str, float]

    @classmethod
    def of(cls, a: Answer) -> AnswerOut:
        return cls(
            question=a.question,
            answer=a.text,
            answerable=a.answerable,
            citations=[
                CitationOut(
                    marker=c.marker,
                    document_id=c.chunk.document_id,
                    filename=c.chunk.filename,
                    page=c.chunk.page,
                    section=c.chunk.section,
                    location=c.chunk.location,
                    quote=c.quote,
                )
                for c in a.citations
            ],
            sources=[
                SourceOut(
                    chunk_id=s.chunk.id,
                    location=s.chunk.location,
                    score=round(s.score, 4),
                    signals={k: round(v, 4) for k, v in s.signals.items()},
                    text=s.chunk.text,
                )
                for s in a.sources
            ],
            usage=UsageOut(**asdict(a.usage)) if a.usage else None,
            latency_ms=a.latency_ms,
        )
