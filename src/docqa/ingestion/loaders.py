"""Turn an uploaded file into located text: PDF pages, DOCX sections, Markdown sections, plain text."""

from __future__ import annotations

import io
import re
from collections.abc import Callable
from pathlib import PurePath

from docx import Document as DocxDocument
from docx.table import Table
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from docqa.models import PageText


class UnsupportedFileType(ValueError):
    """The file extension has no loader."""


class UnreadableDocument(ValueError):
    """The file has a supported extension but its content cannot be read, or holds no text."""


def load_pdf(data: bytes) -> list[PageText]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise UnreadableDocument("encrypted PDFs are not supported")
        pages = [PageText(text=_normalise(page.extract_text() or ""), page=i) for i, page in enumerate(reader.pages, 1)]
    except PdfReadError as exc:
        raise UnreadableDocument(f"not a readable PDF: {exc}") from exc
    return [p for p in pages if p.text]


def load_docx(data: bytes) -> list[PageText]:
    """DOCX has no stable page numbers (they depend on rendering), so we locate text by heading instead."""
    try:
        doc = DocxDocument(io.BytesIO(data))
    except Exception as exc:  # python-docx raises several unrelated types for corrupt files
        raise UnreadableDocument(f"not a readable DOCX: {exc}") from exc

    sections: list[PageText] = []
    heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        text = _normalise("\n".join(buffer))
        if text:
            sections.append(PageText(text=text, section=heading))
        buffer.clear()

    # iter_inner_content yields paragraphs and tables in document order, so a table stays in its section.
    for block in doc.iter_inner_content():
        if isinstance(block, Table):
            # tables carry facts people ask about; keep each row as one pipe-separated line
            buffer.extend(" | ".join(cell.text.strip() for cell in row.cells) for row in block.rows)
            continue
        style = (block.style.name if block.style is not None else "") or ""
        if style.lower().startswith(("heading", "title")) and block.text.strip():
            flush()
            heading = block.text.strip()
        elif block.text.strip():
            buffer.append(block.text)
    flush()
    return sections


_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def load_markdown(data: bytes) -> list[PageText]:
    sections: list[PageText] = []
    heading: str | None = None
    buffer: list[str] = []
    in_code = False
    for line in _decode(data).splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _MD_HEADING.match(line)
        if match:
            if text := _normalise("\n".join(buffer)):
                sections.append(PageText(text=text, section=heading))
            buffer.clear()
            heading = match.group(2)
        else:
            buffer.append(line)
    if text := _normalise("\n".join(buffer)):
        sections.append(PageText(text=text, section=heading))
    return sections


def load_text(data: bytes) -> list[PageText]:
    text = _normalise(_decode(data))
    return [PageText(text=text)] if text else []


LOADERS: dict[str, Callable[[bytes], list[PageText]]] = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".txt": load_text,
}


def load(filename: str, data: bytes) -> list[PageText]:
    suffix = PurePath(filename).suffix.lower()
    loader = LOADERS.get(suffix)
    if loader is None:
        raise UnsupportedFileType(
            f"unsupported file type {suffix or '(none)'}; supported: {', '.join(sorted(LOADERS))}"
        )
    pages = loader(data)
    if not pages:
        raise UnreadableDocument("no extractable text (scanned PDFs need OCR, which is not supported yet)")
    return pages


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t ]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def _normalise(text: str) -> str:
    """Repair the usual PDF extraction damage: words hyphenated across lines, runs of spaces, blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", text).strip()
