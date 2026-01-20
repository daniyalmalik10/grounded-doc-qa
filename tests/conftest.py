from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path

import pytest
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

from docqa.config import Settings
from docqa.llm.base import LLMResponse
from docqa.models import Chunk, ScoredChunk
from docqa.service import DocQAService

CORPUS = Path(__file__).parent.parent / "eval" / "corpus"


def make_pdf(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    styles = getSampleStyleSheet()
    story: list[object] = []
    for i, text in enumerate(pages):
        if i:
            story.append(PageBreak())
        story.append(Paragraph(text, styles["BodyText"]))
    SimpleDocTemplate(buf, pagesize=A4, invariant=1).build(story)
    return buf.getvalue()


def make_docx(sections: dict[str, list[str]]) -> bytes:
    doc = Document()
    for heading, paragraphs in sections.items():
        doc.add_heading(heading, level=1)
        for p in paragraphs:
            doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def chunk(text: str, i: int = 0, filename: str = "doc.pdf", page: int | None = 1, document_id: str = "d1") -> Chunk:
    return Chunk(id=f"c{i}", document_id=document_id, filename=filename, ordinal=i, text=text, page=page)


def scored(*texts: str) -> list[ScoredChunk]:
    return [ScoredChunk(chunk(t, i, page=i + 1), 1.0 / (i + 1)) for i, t in enumerate(texts)]


class FakeLLM:
    """Returns scripted replies and records prompts."""

    name = "fake"
    model = "fake-1"

    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, system: str, prompt: str) -> LLMResponse:
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(reply, self.name, self.model, 10, 5)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}", llm="extractive", embedder="hashing")


@pytest.fixture
def make_service(settings: Settings) -> Callable[..., DocQAService]:
    def factory(**kwargs: object) -> DocQAService:
        return DocQAService(settings, **kwargs)  # type: ignore[arg-type]

    return factory
