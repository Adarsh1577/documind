"""Turn text into vectors (embeddings) so we can search by meaning, not just keywords.

The model runs locally (no API key, no cost). The first call downloads it (~90 MB).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, good baseline; we can compare others in the eval


class Embedder(Protocol):
    """Anything with embed(list[str]) -> list[list[float]] works, which keeps tests simple."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = MODEL_NAME):
        # Imported here so the rest of the app (and the tests) load fast without torch.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,  # unit length, so cosine similarity = dot product
            show_progress_bar=False,
        )
        return vectors.tolist()


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformerEmbedder:
    """Load the model once and reuse it."""
    return SentenceTransformerEmbedder()
