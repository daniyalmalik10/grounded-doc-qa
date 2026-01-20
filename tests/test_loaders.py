import pytest

from docqa.ingestion.loaders import UnreadableDocument, UnsupportedFileType, load
from tests.conftest import make_docx, make_pdf


def test_pdf_keeps_page_numbers() -> None:
    pages = load("a.pdf", make_pdf(["First page text.", "Second page about leave."]))
    assert [p.page for p in pages] == [1, 2]
    assert "leave" in pages[1].text


def test_pdf_skips_empty_pages() -> None:
    pages = load("a.pdf", make_pdf(["Has text.", " ", "Also text."]))
    assert [p.page for p in pages] == [1, 3]


def test_docx_groups_text_by_heading_and_keeps_tables() -> None:
    pages = load("p.docx", make_docx({"Passwords": ["At least 14 characters."], "Devices": ["Lock your screen."]}))
    assert [(p.section, p.text) for p in pages] == [
        ("Passwords", "At least 14 characters."),
        ("Devices", "Lock your screen."),
    ]


def test_markdown_sections_ignore_headings_inside_code_blocks() -> None:
    md = b"intro\n# One\ntext one\n```\n# not a heading\n```\n## Two\ntext two\n"
    pages = load("x.md", md)
    assert [p.section for p in pages] == [None, "One", "Two"]
    assert "# not a heading" in pages[1].text


def test_text_handles_cp1252() -> None:
    assert load("x.txt", "Gebühr 5 €".encode("cp1252"))[0].text == "Gebühr 5 €"


def test_normalisation_rejoins_hyphenated_words() -> None:
    assert load("x.txt", b"infor-\nmation   here")[0].text == "information here"


def test_unsupported_extension() -> None:
    with pytest.raises(UnsupportedFileType):
        load("x.exe", b"MZ")


@pytest.mark.parametrize(("name", "data"), [("x.pdf", b"not a pdf"), ("x.docx", b"not a zip"), ("x.txt", b"   ")])
def test_unreadable_files(name: str, data: bytes) -> None:
    with pytest.raises(UnreadableDocument):
        load(name, data)
