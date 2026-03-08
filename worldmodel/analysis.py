from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .model import WorldModel


@dataclass
class Analogy:
    """A detected cross-domain analogy.

    "A is to B in domain X as C is to D in domain Y"
    """

    domain_a: str
    concept_a1: str
    concept_a2: str
    domain_b: str
    concept_b1: str
    concept_b2: str
    structural_similarity: float  # how close the relationships match


@dataclass
class DomainSimilarityMap:
    """How two domains relate structurally.

    Compares the internal similarity structure of two domains by
    correlating their concept-pair similarity matrices.
    """

    domain_a: str
    domain_b: str
    structural_correlation: float  # Pearson correlation of sim matrices
    shared_concepts: list[str]  # concepts present in both domains


@dataclass
class AnomalyResult:
    """A concept detected in an unexpected domain context."""

    concept: str
    expected_domain: str  # where the concept is most "at home"
    expected_score: float
    actual_domain: str  # where it was found
    actual_score: float
    anomaly_score: float  # higher = more anomalous


class CrossDomainAnalyzer:
    """Analyzes structural relationships across domains.

    This is the foundation for:
    - Analogical reasoning (electricity:wire :: water:pipe)
    - Anomaly detection (motor oil in a salad recipe)
    - Knowledge gap identification (missing connections)
    - Domain similarity mapping (which domains are structurally alike)
    """

    def __init__(self, world_model: WorldModel) -> None:
        self._wm = world_model

    def similarity_matrix(self, domain: str) -> tuple[list[str], np.ndarray]:
        """Build an NxN similarity matrix for all concepts in a domain.

        Returns:
            (concept_names, matrix) where matrix[i][j] is the similarity
            between concept i and concept j within the domain context.
        """
        self._wm._ensure_domain_layer(domain)

        dom = self._wm._domains[domain]
        names = sorted(dom.all_concept_names())

        layer = f"domain:{domain}"
        vecs = []
        valid_names = []
        for n in names:
            v = self._wm._store.get_vector(n, layer)
            if v is not None:
                vecs.append(v)
                valid_names.append(n)

        if not vecs:
            return [], np.array([])

        matrix = np.stack(vecs)  # (N, dim)
        sim_matrix = matrix @ matrix.T  # (N, N) cosine similarities

        return valid_names, sim_matrix

    def domain_similarity(
        self, domain_a: str, domain_b: str
    ) -> DomainSimilarityMap:
        """Compare the internal structure of two domains.

        Finds concepts shared between both domains, builds similarity
        matrices for those shared concepts in each domain's context,
        then computes the Pearson correlation between the two matrices.

        High correlation means the domains organize shared concepts
        in similar ways.  Low correlation means the same concepts
        have very different relationships in the two domains.
        """
        dom_a = self._wm._domains[domain_a]
        dom_b = self._wm._domains[domain_b]

        shared = sorted(
            dom_a.all_concept_names() & dom_b.all_concept_names()
        )

        if len(shared) < 2:
            return DomainSimilarityMap(
                domain_a=domain_a,
                domain_b=domain_b,
                structural_correlation=0.0,
                shared_concepts=shared,
            )

        # Build sim matrices for shared concepts in each domain
        self._wm._ensure_domain_layer(domain_a)
        self._wm._ensure_domain_layer(domain_b)

        def _build_sub_matrix(domain: str, names: list[str]) -> np.ndarray:
            layer = f"domain:{domain}"
            vecs = [self._wm._store.get_vector(n, layer) for n in names]
            mat = np.stack(vecs)
            return mat @ mat.T

        mat_a = _build_sub_matrix(domain_a, shared)
        mat_b = _build_sub_matrix(domain_b, shared)

        # Extract upper triangle (exclude diagonal)
        mask = np.triu_indices(len(shared), k=1)
        vals_a = mat_a[mask]
        vals_b = mat_b[mask]

        # Pearson correlation
        if len(vals_a) < 2 or np.std(vals_a) == 0 or np.std(vals_b) == 0:
            corr = 0.0
        else:
            corr = float(np.corrcoef(vals_a, vals_b)[0, 1])

        return DomainSimilarityMap(
            domain_a=domain_a,
            domain_b=domain_b,
            structural_correlation=corr,
            shared_concepts=shared,
        )

    def find_analogies(
        self,
        domain_a: str,
        domain_b: str,
        top_k: int = 5,
    ) -> list[Analogy]:
        """Find structural analogies between two domains.

        Looks for concept pairs (A1, A2) in domain_a and (B1, B2) in
        domain_b where the relationship between A1-A2 mirrors the
        relationship between B1-B2.

        Example: if domain_a="biology" and domain_b="emotions":
            "heart is to blood in biology as heart is to love in emotions"

        Args:
            domain_a: First domain.
            domain_b: Second domain.
            top_k: Number of top analogies to return.
        """
        names_a, mat_a = self.similarity_matrix(domain_a)
        names_b, mat_b = self.similarity_matrix(domain_b)

        if len(names_a) < 2 or len(names_b) < 2:
            return []

        analogies: list[Analogy] = []

        # For each pair in domain_a, find the most structurally
        # similar pair in domain_b
        for i in range(len(names_a)):
            for j in range(i + 1, len(names_a)):
                sim_a = mat_a[i, j]
                # Represent the relationship as a "relationship vector"
                # For simplicity, use the similarity value and find
                # pairs in domain_b with matching similarity

                best_match_sim = -1.0
                best_bi, best_bj = 0, 0

                for bi in range(len(names_b)):
                    for bj in range(bi + 1, len(names_b)):
                        sim_b = mat_b[bi, bj]
                        # How close are the two relationship strengths?
                        match = 1.0 - abs(sim_a - sim_b)
                        if match > best_match_sim:
                            best_match_sim = match
                            best_bi, best_bj = bi, bj

                # Skip trivial analogies (same concept name in both)
                if (names_a[i] == names_b[best_bi] and
                        names_a[j] == names_b[best_bj]):
                    continue

                analogies.append(Analogy(
                    domain_a=domain_a,
                    concept_a1=names_a[i],
                    concept_a2=names_a[j],
                    domain_b=domain_b,
                    concept_b1=names_b[best_bi],
                    concept_b2=names_b[best_bj],
                    structural_similarity=best_match_sim,
                ))

        analogies.sort(key=lambda a: a.structural_similarity, reverse=True)
        return analogies[:top_k]

    def detect_anomalies(
        self,
        text: str,
        stated_domain: str,
        threshold: float = 0.3,
    ) -> list[AnomalyResult]:
        """Detect concepts that seem out of place in a domain.

        Given a text and the domain it's supposedly about, identifies
        concepts that have much higher similarity to a different domain.

        Example: "Put motor oil in the salad" in the food domain
        -> "motor oil" is anomalous (high in automotive, low in food)

        Args:
            text: Input text to analyze.
            stated_domain: The domain this text is supposed to belong to.
            threshold: Minimum anomaly score to report.
        """
        # Query in the stated domain
        stated_results = self._wm.query(text, domain=stated_domain, top_k=10)

        anomalies: list[AnomalyResult] = []

        for result in stated_results:
            cname = result.concept.name
            stated_score = result.score

            # Find the concept's best-fit domain
            best_domain = stated_domain
            best_score = stated_score

            for dname in self._wm._domains:
                if dname == stated_domain:
                    continue
                if cname not in self._wm._domains[dname].all_concept_names():
                    continue

                self._wm._ensure_domain_layer(dname)
                layer = f"domain:{dname}"
                vec = self._wm._store.get_vector(cname, layer)
                if vec is None:
                    continue

                # Compare concept to the query in this other domain
                query_vec = self._wm._embedder.embed_in_context(
                    text, self._wm._domains[dname].context_string()
                )
                score = float(np.dot(query_vec, vec))

                if score > best_score:
                    best_domain = dname
                    best_score = score

            if best_domain != stated_domain:
                anomaly_score = best_score - stated_score
                if anomaly_score >= threshold:
                    anomalies.append(AnomalyResult(
                        concept=cname,
                        expected_domain=best_domain,
                        expected_score=best_score,
                        actual_domain=stated_domain,
                        actual_score=stated_score,
                        anomaly_score=anomaly_score,
                    ))

        anomalies.sort(key=lambda a: a.anomaly_score, reverse=True)
        return anomalies
