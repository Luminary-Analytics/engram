from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .model import WorldModel


@dataclass
class DomainActivation:
    """Represents how strongly a piece of text activates a domain."""

    domain: str
    score: float
    description: str


@dataclass
class BlendedQueryResult:
    """Result from a multi-domain blended query."""

    concept_name: str
    blended_score: float
    domain_scores: dict[str, float]  # per-domain breakdown


class DomainInference:
    """Automatically infer which domain(s) are relevant for a given input.

    Humans don't consciously pick a "domain" before thinking about
    something.  The domain activates automatically based on context
    cues in the input.  This module replicates that:

        "I saw a red light while driving home"
        -> traffic: 0.72, emotions: 0.15, food: 0.08, biology: 0.05

    It also supports blended queries where multiple domains contribute
    proportionally to the result, reflecting how real thoughts often
    span multiple frames simultaneously.
    """

    def __init__(self, world_model: WorldModel) -> None:
        self._wm = world_model
        self._domain_embeddings: dict[str, np.ndarray] = {}

    def _ensure_domain_embeddings(self) -> None:
        """Cache embeddings for all domain descriptions."""
        for dname, dom in self._wm._domains.items():
            if dname not in self._domain_embeddings:
                self._domain_embeddings[dname] = self._wm._embedder.embed(
                    dom.context_string()
                )

    def infer(self, text: str, top_k: int | None = None) -> list[DomainActivation]:
        """Determine which domains a piece of text activates.

        Computes cosine similarity between the text embedding and each
        domain's description embedding, then normalizes to produce
        activation weights that sum to 1.0.

        Args:
            text: The input text to classify.
            top_k: If set, only return the top-k most activated domains.

        Returns:
            List of DomainActivation objects sorted by score descending.
        """
        self._ensure_domain_embeddings()

        if not self._domain_embeddings:
            return []

        text_vec = self._wm._embedder.embed(text)

        activations: list[DomainActivation] = []
        raw_scores: list[float] = []

        for dname, dom in self._wm._domains.items():
            dom_vec = self._domain_embeddings[dname]
            score = float(np.dot(text_vec, dom_vec))
            raw_scores.append(score)
            activations.append(DomainActivation(
                domain=dname,
                score=score,
                description=dom.description,
            ))

        # Normalize with softmax to get probability-like weights
        scores_arr = np.array(raw_scores)
        # Temperature-scaled softmax (lower temp = sharper distribution)
        temperature = 0.1
        exp_scores = np.exp((scores_arr - scores_arr.max()) / temperature)
        weights = exp_scores / exp_scores.sum()

        for i, act in enumerate(activations):
            act.score = float(weights[i])

        activations.sort(key=lambda a: a.score, reverse=True)

        if top_k is not None:
            activations = activations[:top_k]

        return activations

    def blended_query(
        self,
        text: str,
        top_k: int = 5,
        activation_threshold: float = 0.1,
    ) -> list[BlendedQueryResult]:
        """Query across multiple domains, weighted by activation strength.

        Instead of querying a single domain, this:
        1. Infers domain activations for the input text
        2. Queries each sufficiently-activated domain
        3. Blends results using activation weights

        This models how humans process ambiguous inputs that span
        multiple frames.  "My heart is racing" activates both
        biology (heart = organ) and emotions (racing = excitement).

        Args:
            text: The query text.
            top_k: Number of results to return.
            activation_threshold: Minimum activation to include a domain.

        Returns:
            Blended results combining multiple domain perspectives.
        """
        activations = self.infer(text)
        active_domains = [
            a for a in activations if a.score >= activation_threshold
        ]

        if not active_domains:
            # Fall back to global query
            results = self._wm.query(text, top_k=top_k)
            return [
                BlendedQueryResult(
                    concept_name=r.concept.name,
                    blended_score=r.score,
                    domain_scores={},
                )
                for r in results
            ]

        # Query each active domain and accumulate weighted scores
        concept_scores: dict[str, dict[str, float]] = {}  # name -> {domain: score}
        concept_blended: dict[str, float] = {}  # name -> weighted sum

        for activation in active_domains:
            dname = activation.domain
            weight = activation.score

            domain_results = self._wm.query(
                text, domain=dname, top_k=top_k * 2
            )

            for r in domain_results:
                cname = r.concept.name
                if cname not in concept_scores:
                    concept_scores[cname] = {}
                    concept_blended[cname] = 0.0

                concept_scores[cname][dname] = r.score
                concept_blended[cname] += r.score * weight

        # Sort by blended score and return top_k
        sorted_names = sorted(
            concept_blended.keys(),
            key=lambda n: concept_blended[n],
            reverse=True,
        )[:top_k]

        return [
            BlendedQueryResult(
                concept_name=name,
                blended_score=concept_blended[name],
                domain_scores=concept_scores[name],
            )
            for name in sorted_names
        ]
