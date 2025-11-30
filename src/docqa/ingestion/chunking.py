"""Split located text into overlapping chunks that never cross a page or section boundary.

Keeping each chunk inside one page means every chunk has exactly one citation target. The cost is
that a passage running across a page break is split in two; the overlap and top-k retrieval usually
recover it, and the evaluation set has questions that check this.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator

from docqa.models import Chunk, PageText

# A sentence ends at . ! ? followed by whitespace, or at a paragraph break.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")
_ABBREVIATIONS = ("dr.", "mr.", "mrs.", "ms.", "prof.", "e.g.", "i.e.", "no.", "approx.", "vs.", "etc.")


def _lines_to_units(text: str) -> list[str]:
    """Split off short unpunctuated lines (headings, table rows) so they do not glue onto the next sentence.

    PDF text arrives with hard line wraps; a wrapped prose line is long, a heading is short.
    """
    units: list[str] = []
    buffer: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        is_heading = 0 < len(stripped.split()) <= 8 and not stripped.endswith((".", ",", ";", ":", "!", "?"))
        if is_heading:
            if buffer:
                units.append(" ".join(buffer))
                buffer = []
            units.append(stripped)
        elif stripped:
            buffer.append(stripped)
        elif buffer:
            units.append(" ".join(buffer))
            buffer = []
    if buffer:
        units.append(" ".join(buffer))
    return units


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for unit in _lines_to_units(text):
        for raw in _SENTENCE_SPLIT.split(unit):
            piece = " ".join(raw.split())
            if not piece:
                continue
            if sentences and sentences[-1].lower().endswith(_ABBREVIATIONS):
                sentences[-1] = f"{sentences[-1]} {piece}"
            else:
                sentences.append(piece)
    return sentences


def _windows(sentences: list[str], size: int, overlap: int) -> Iterator[str]:
    """Pack whole sentences into windows of about ``size`` words, repeating ~``overlap`` words."""
    current: list[str] = []
    words = 0
    for sentence in sentences:
        n = len(sentence.split())
        if n > size:  # a giant "sentence" (tables, lists without punctuation): hard-split it by words
            if current:
                yield " ".join(current)
                current, words = [], 0
            tokens = sentence.split()
            step = max(size - overlap, 1)
            for start in range(0, len(tokens), step):
                yield " ".join(tokens[start : start + size])
                if start + size >= len(tokens):
                    break
            continue
        if current and words + n > size:
            yield " ".join(current)
            # carry trailing sentences forward as overlap
            carry: list[str] = []
            carried = 0
            for prev in reversed(current):
                carried += len(prev.split())
                if carried > overlap:
                    break
                carry.insert(0, prev)
            current, words = carry, sum(len(s.split()) for s in carry)
        current.append(sentence)
        words += n
    if current:
        yield " ".join(current)


def chunk_pages(
    pages: Iterable[PageText],
    *,
    document_id: str,
    filename: str,
    size: int = 180,
    overlap: int = 40,
) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    chunks: list[Chunk] = []
    for page in pages:
        for text in _windows(split_sentences(page.text), size, overlap):
            ordinal = len(chunks)
            chunk_id = hashlib.sha1(f"{document_id}:{ordinal}".encode(), usedforsecurity=False).hexdigest()[:16]
            chunks.append(
                Chunk(
                    id=chunk_id,
                    document_id=document_id,
                    filename=filename,
                    ordinal=ordinal,
                    text=text,
                    page=page.page,
                    section=page.section,
                )
            )
    return chunks
