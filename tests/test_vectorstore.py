"""Tests for the vector store. A tiny fake embedder is used so tests run fast and offline."""

import math
import re
import zlib

import pytest

from app.ingest import Chunk
from app.vectorstore import VectorStore

DIMS = 256


class FakeEmbedder:
    """Bag-of-words hashing: texts sharing words get similar vectors. Not smart, but deterministic."""

    def embed(self, texts):
        vectors = []
        for text in texts:
            vec = [0.0] * DIMS
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vec[zlib.crc32(word.encode()) % DIMS] += 1.0
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            vectors.append([x / norm for x in vec])
        return vectors


def make_chunks():
    return [
        Chunk("a.pdf::p1::c0", "a.pdf", 1, "Photosynthesis converts sunlight water and carbon dioxide into glucose"),
        Chunk("a.pdf::p2::c0", "a.pdf", 2, "The mitochondria produce energy for the cell through respiration"),
        Chunk("b.pdf::p1::c0", "b.pdf", 1, "Binary search halves the sorted array each step in logarithmic time"),
    ]


@pytest.fixture
def store(tmp_path):
    return VectorStore(path=str(tmp_path / "db"), collection="test", embedder=FakeEmbedder())


def test_search_returns_most_relevant_chunk_first(store):
    store.add_chunks(make_chunks())
    hits = store.search("how does binary search work on a sorted array", k=2)
    assert hits[0].file == "b.pdf"
    assert hits[0].page == 1
    assert hits[0].score >= hits[1].score


def test_results_carry_page_and_text(store):
    store.add_chunks(make_chunks())
    hit = store.search("mitochondria energy cell", k=1)[0]
    assert (hit.file, hit.page) == ("a.pdf", 2)
    assert "mitochondria" in hit.text


def test_adding_same_chunks_twice_does_not_duplicate(store):
    store.add_chunks(make_chunks())
    store.add_chunks(make_chunks())
    assert store.count() == 3


def test_filter_by_file(store):
    store.add_chunks(make_chunks())
    hits = store.search("energy and sunlight", k=5, file="a.pdf")
    assert {h.file for h in hits} == {"a.pdf"}


def test_k_larger_than_store_is_fine(store):
    store.add_chunks(make_chunks())
    assert len(store.search("anything", k=50)) == 3


def test_search_on_empty_store_returns_empty_list(store):
    assert store.search("hello") == []


def test_delete_file(store):
    store.add_chunks(make_chunks())
    store.delete_file("a.pdf")
    assert store.count() == 1
    assert store.search("sunlight", k=5)[0].file == "b.pdf"


def test_store_persists_between_instances(tmp_path):
    path = str(tmp_path / "db")
    first = VectorStore(path=path, collection="persist", embedder=FakeEmbedder())
    first.add_chunks(make_chunks())
    second = VectorStore(path=path, collection="persist", embedder=FakeEmbedder())
    assert second.count() == 3
