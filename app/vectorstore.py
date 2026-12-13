"""Store chunk embeddings in ChromaDB and search them."""

from __future__ import annotations

from dataclasses import dataclass

import chromadb

from app.embeddings import Embedder, get_embedder
from app.ingest import Chunk


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    file: str
    page: int
    text: str
    score: float  # cosine similarity, higher is better (1.0 = identical meaning)


class VectorStore:
    def __init__(
        self,
        path: str | None = "chroma_db",
        collection: str = "documind",
        embedder: Embedder | None = None,
    ):
        # path=None keeps everything in memory (used by tests).
        self.client = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
        self._embedder = embedder
        self.collection = self.client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,  # we always pass our own embeddings
        )

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_embedder()
        return self._embedder

    def add_chunks(self, chunks: list[Chunk], batch_size: int = 64) -> int:
        """Embed and store chunks. Re-adding the same chunk id overwrites it (no duplicates)."""
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self.collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                embeddings=self.embedder.embed([c.text for c in batch]),
                metadatas=[{"file": c.file, "page": c.page} for c in batch],
            )
        return len(chunks)

    def search(self, query: str, k: int = 4, file: str | None = None) -> list[SearchResult]:
        """Return the k chunks closest in meaning to the query, optionally within one file."""
        total = self.collection.count()
        if total == 0:
            return []
        result = self.collection.query(
            query_embeddings=self.embedder.embed([query]),
            n_results=min(k, total),
            where={"file": file} if file else None,
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchResult(
                chunk_id=chunk_id,
                file=meta["file"],
                page=meta["page"],
                text=doc,
                score=round(1.0 - dist, 4),
            )
            for chunk_id, doc, meta, dist in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]

    def count(self) -> int:
        return self.collection.count()

    def delete_file(self, file: str) -> None:
        self.collection.delete(where={"file": file})
