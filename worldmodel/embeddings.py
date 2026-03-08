from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingProvider:
    """Wraps a sentence-transformer model with context-conditioned embedding support."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._model = SentenceTransformer(model_name)

    @property
    def dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()

    def embed(self, text: str) -> np.ndarray:
        """Embed raw text."""
        return self._model.encode(text, normalize_embeddings=True)

    def embed_in_context(self, text: str, context: str) -> np.ndarray:
        """Embed text conditioned on a domain context.

        The context string shifts the embedding so that the same word
        occupies a different position in vector space depending on scope.
        E.g. embed_in_context("red", "traffic and road safety") places
        "red" near "stop" and "danger" rather than near "tomato".
        """
        conditioned = f"In the context of {context}: {text}"
        return self._model.encode(conditioned, normalize_embeddings=True)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed multiple texts at once (faster than one-by-one)."""
        return self._model.encode(texts, normalize_embeddings=True)

    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two normalized vectors."""
        return float(np.dot(a, b))
