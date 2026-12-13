"""API tests: a fake embedder and fake LLM are used, so no model download or API key is needed."""

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app.main import create_app, safe_filename
from app.rag import NOT_FOUND
from app.vectorstore import VectorStore
from tests.test_rag import FakeLLM
from tests.test_vectorstore import FakeEmbedder


def make_pdf_bytes(page_texts):
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def make_store(tmp_path):
    return VectorStore(path=str(tmp_path / "db"), collection="api_test", embedder=FakeEmbedder())


@pytest.fixture
def client(tmp_path):
    app = create_app(
        store=make_store(tmp_path),
        llm=FakeLLM("Binary search halves the array. [notes.pdf, p.1]"),
        upload_dir=str(tmp_path / "uploads"),
    )
    return TestClient(app)


def upload(client, name, data, content_type="application/pdf"):
    return client.post("/upload", files={"file": (name, data, content_type)})


NOTES = make_pdf_bytes(
    [
        "Binary search halves a sorted array at each step so it runs in logarithmic time.",
        "Photosynthesis converts sunlight water and carbon dioxide into glucose.",
    ]
)


def test_health_starts_empty(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "chunks_indexed": 0}


def test_upload_indexes_the_pdf(client):
    response = upload(client, "notes.pdf", NOTES)
    assert response.status_code == 200
    body = response.json()
    assert body["file"] == "notes.pdf"
    assert body["pages"] == 2
    assert body["chunks"] >= 2
    assert client.get("/health").json()["chunks_indexed"] == body["chunks"]


def test_reuploading_the_same_file_does_not_duplicate(client):
    first = upload(client, "notes.pdf", NOTES).json()["chunks"]
    upload(client, "notes.pdf", NOTES)
    assert client.get("/health").json()["chunks_indexed"] == first


def test_upload_rejects_non_pdf_names(client):
    response = upload(client, "notes.txt", b"hello", content_type="text/plain")
    assert response.status_code == 400


def test_upload_rejects_fake_pdf(client):
    response = upload(client, "fake.pdf", b"this is not a pdf")
    assert response.status_code == 400


def test_upload_rejects_pdf_without_text(client):
    response = upload(client, "blank.pdf", make_pdf_bytes([""]))
    assert response.status_code == 422
    assert "scanned" in response.json()["detail"]


def test_ask_returns_answer_and_sources(client):
    upload(client, "notes.pdf", NOTES)
    response = client.post("/ask", json={"question": "how does binary search work on a sorted array"})
    assert response.status_code == 200
    body = response.json()
    assert body["found"] is True
    assert "[notes.pdf, p.1]" in body["answer"]
    assert body["sources"][0]["page"] == 1
    assert body["sources"][0]["file"] == "notes.pdf"


def test_ask_with_no_documents_says_not_found(client):
    body = client.post("/ask", json={"question": "anything at all"}).json()
    assert body["answer"] == NOT_FOUND
    assert body["found"] is False
    assert body["sources"] == []


def test_ask_rejects_bad_input(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "k": 99}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422


def test_missing_api_key_returns_503(tmp_path, monkeypatch):
    def no_key():
        raise RuntimeError("GEMINI_API_KEY is not set.")

    monkeypatch.setattr(main_module, "get_llm", no_key)
    app = create_app(store=make_store(tmp_path), llm=None, upload_dir=str(tmp_path / "up"))
    response = TestClient(app).post("/ask", json={"question": "a valid question"})
    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_llm_failure_returns_502(tmp_path):
    class BrokenLLM:
        def generate(self, prompt):
            raise ConnectionError("network down")

    store = make_store(tmp_path)
    app = create_app(store=store, llm=BrokenLLM(), upload_dir=str(tmp_path / "up"))
    client = TestClient(app)
    upload(client, "notes.pdf", NOTES)
    response = client.post("/ask", json={"question": "what is binary search"})
    assert response.status_code == 502


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("notes.pdf", "notes.pdf"),
        ("../../etc/passwd.pdf", "passwd.pdf"),
        ("my notes (final).pdf", "my_notes_final_.pdf"),
        ("C:\\Users\\me\\file.pdf", "file.pdf"),
    ],
)
def test_safe_filename(raw, expected):
    assert safe_filename(raw) == expected
