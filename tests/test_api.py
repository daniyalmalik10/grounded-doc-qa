from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from docqa.api.app import create_app
from docqa.config import Settings
from tests.conftest import make_pdf

PDF = make_pdf(["Intro page.", "Full-time employees receive 28 days of paid annual leave."])


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings.model_copy(update={"max_upload_mb": 1}))) as c:
        yield c


def test_upload_list_ask_delete(client: TestClient) -> None:
    r = client.post("/api/documents", files={"file": ("../../etc/handbook.pdf", PDF, "application/pdf")})
    assert r.status_code == 201
    doc = r.json()["document"]
    assert doc["filename"] == "handbook.pdf"  # client-supplied path is stripped
    assert doc["locations"] == 2

    assert client.post("/api/documents", files={"file": ("again.pdf", PDF)}).json()["duplicate"] is True
    assert [d["id"] for d in client.get("/api/documents").json()] == [doc["id"]]

    answer = client.post("/api/ask", json={"question": "How many days of annual leave do employees get?"}).json()
    assert answer["answerable"]
    assert answer["citations"][0] | {"quote": None} == answer["citations"][0] | {
        "quote": None,
        "filename": "handbook.pdf",
        "page": 2,
    }
    assert answer["sources"]

    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 404
    assert client.get("/api/health").json()["chunks"] == 0


def test_rejects_unsupported_and_unreadable_and_large_files(client: TestClient) -> None:
    assert client.post("/api/documents", files={"file": ("x.exe", b"MZ")}).status_code == 415
    assert client.post("/api/documents", files={"file": ("x.pdf", b"garbage")}).status_code == 422
    big = b"a " * (600 * 1024)
    assert client.post("/api/documents", files={"file": ("big.txt", big)}).status_code == 413


def test_question_validation(client: TestClient) -> None:
    assert client.post("/api/ask", json={"question": "x"}).status_code == 422
    assert client.post("/api/ask", json={"question": "valid question", "top_k": 99}).status_code == 422


def test_ui_is_served(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "Grounded Doc Q&amp;A" in r.text
