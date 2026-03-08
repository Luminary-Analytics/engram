from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Concept:
    """A single concept in the World Model.

    Each concept has a base embedding (context-free) plus cached
    context-conditioned embeddings that are lazily computed per domain.
    """

    name: str
    description: str
    base_embedding: np.ndarray
    domain_names: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    # domain_key -> conditioned embedding (populated lazily)
    _context_embeddings: dict[str, np.ndarray] = field(
        default_factory=dict, repr=False
    )

    def get_context_embedding(self, domain_key: str) -> np.ndarray | None:
        """Return cached context embedding for a domain, or None."""
        return self._context_embeddings.get(domain_key)

    def set_context_embedding(self, domain_key: str, vec: np.ndarray) -> None:
        """Cache a context-conditioned embedding for a domain."""
        self._context_embeddings[domain_key] = vec

    @property
    def embedding_text(self) -> str:
        """The text used for embedding — combines name and description."""
        if self.description:
            return f"{self.name}: {self.description}"
        return self.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Concept):
            return self.name == other.name
        return NotImplemented
