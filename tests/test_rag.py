"""RAG tests use a fake LLM and fake embedder, so no API key or internet is needed."""

import pytest

from app import llm as llm_module
from app.rag import NOT_FOUND, answer_question, build_prompt
from app.vectorstore import VectorStore
from tests.test_vectorstore import FakeEmbedder, make_chunks


class FakeLLM:
    def __init__(self, reply="Binary search halves the array. [b.pdf, p.1]"):
        self.reply = reply
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.reply


@pytest.fixture
def store(tmp_path):
    s = VectorStore(path=str(tmp_path / "db"), collection="rag", embedder=FakeEmbedder())
    s.add_chunks(make_chunks())
    return s


def test_answer_returns_llm_text_and_sources(store):
    fake = FakeLLM()
    result = answer_question("how does binary search work on a sorted array", store, fake, k=2)
    assert result.answer == fake.reply
    assert result.sources[0].file == "b.pdf"
    assert len(fake.prompts) == 1


def test_prompt_contains_question_context_and_page(store):
    hits = store.search("binary search sorted array", k=1)
    prompt = build_prompt("What is binary search?", hits)
    assert "What is binary search?" in prompt
    assert "b.pdf, p.1" in prompt
    assert "Binary search halves the sorted array" in prompt
    assert NOT_FOUND in prompt  # the model is told exactly what to say when unsure


def test_empty_store_skips_the_llm(tmp_path):
    empty = VectorStore(path=str(tmp_path / "empty"), collection="empty_store", embedder=FakeEmbedder())
    fake = FakeLLM()
    result = answer_question("anything", empty, fake)
    assert result.answer == NOT_FOUND
    assert result.sources == []
    assert fake.prompts == []


def test_filter_by_file_limits_sources(store):
    result = answer_question("energy sunlight", store, FakeLLM(), k=5, file="a.pdf")
    assert {s.file for s in result.sources} == {"a.pdf"}


def test_missing_api_key_gives_clear_error(monkeypatch):
    monkeypatch.setattr(llm_module, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        llm_module.get_llm()
