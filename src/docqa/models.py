"""Domain objects shared by ingestion, retrieval, generation and the API."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class PageText:
    """Text of one location in a source file: a PDF page, or a section of a DOCX/Markdown file."""

    text: str
    page: int | None = None  # 1-based; None for formats without pages
    section: str | None = None  # nearest heading, when the format has headings


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    document_id: str
    filename: str
    ordinal: int  # position within the document
    text: str
    page: int | None = None
    section: str | None = None

    @property
    def location(self) -> str:
        """Human-readable location used in citations, e.g. ``handbook.pdf, p. 3``."""
        parts = [self.filename]
        if self.page is not None:
            parts.append(f"p. {self.page}")
        if self.section:
            parts.append(f"§ {self.section}")
        return ", ".join(parts)


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    # Per-signal scores, kept for debugging and for the evaluation report.
    signals: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Citation:
    marker: int  # the [n] used in the answer text
    chunk: Chunk
    quote: str


@dataclass(frozen=True, slots=True)
class Usage:
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    text: str
    citations: list[Citation]
    answerable: bool
    sources: list[ScoredChunk]
    usage: Usage | None = None
    latency_ms: dict[str, float] = field(default_factory=dict)
