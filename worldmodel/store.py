from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SearchResult:
    name: str
    score: float


class VectorStore:
    """In-memory vector store with scoped similarity search.

    Stores multiple embedding "layers" -- one for the base (global)
    embeddings and one per domain.  Scoped queries use the domain-
    specific layer so that similarity reflects contextual meaning.

    The layered design is central to the World Model concept:
    the same concept name maps to *different* vectors in different
    layers, because each layer represents the concept re-embedded
    under a different domain context.  This is what makes "red"
    similar to "stop" in the traffic layer but similar to "tomato"
    in the food layer.

    Layers:
        "__base__"       -- raw embeddings, no context conditioning
        "domain:traffic" -- embeddings conditioned on traffic context
        "domain:food"    -- embeddings conditioned on food context
        ...
    """

    def __init__(self) -> None:
        # layer_key -> { concept_name -> normalized vector }
        self._layers: dict[str, dict[str, np.ndarray]] = {"__base__": {}}

    def add(
        self,
        name: str,
        vector: np.ndarray,
        layer: str = "__base__",
    ) -> None:
        """Add or update a vector in a layer."""
        if layer not in self._layers:
            self._layers[layer] = {}
        self._layers[layer][name] = vector

    def search(
        self,
        query: np.ndarray,
        top_k: int = 5,
        layer: str = "__base__",
        filter_names: set[str] | None = None,
        exclude_names: set[str] | None = None,
    ) -> list[SearchResult]:
        """Find the top-k most similar vectors in a layer.

        Args:
            query: The query vector (should be normalized).
            top_k: Number of results to return.
            layer: Which embedding layer to search.
            filter_names: If set, only consider these concept names.
            exclude_names: If set, skip these concept names.
        """
        vectors = self._layers.get(layer, {})
        if not vectors:
            return []

        names: list[str] = []
        vecs: list[np.ndarray] = []
        for n, v in vectors.items():
            if filter_names is not None and n not in filter_names:
                continue
            if exclude_names is not None and n in exclude_names:
                continue
            names.append(n)
            vecs.append(v)

        if not vecs:
            return []

        matrix = np.stack(vecs)  # (N, dim)
        scores = matrix @ query  # cosine similarity (vectors are normalized)

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(name=names[i], score=float(scores[i]))
            for i in top_indices
        ]

    def has_layer(self, layer: str) -> bool:
        return layer in self._layers and len(self._layers[layer]) > 0

    def get_vector(self, name: str, layer: str = "__base__") -> np.ndarray | None:
        return self._layers.get(layer, {}).get(name)
