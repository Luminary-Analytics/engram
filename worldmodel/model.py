from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .concept import Concept
from .domain import Domain
from .drift import DriftTracker, DriftReport
from .embeddings import EmbeddingProvider
from .store import VectorStore, SearchResult


@dataclass
class QueryResult:
    """A single result from a World Model query."""

    concept: Concept
    score: float
    domain: str | None = None


class ScopedView:
    """A restricted view of the World Model within a specific domain.

    All queries through this view are automatically scoped to the
    domain's context and concept set.
    """

    def __init__(self, world_model: WorldModel, domain: Domain) -> None:
        self._wm = world_model
        self._domain = domain

    @property
    def domain(self) -> Domain:
        return self._domain

    @property
    def concepts(self) -> list[Concept]:
        return [
            self._wm._concepts[n]
            for n in self._domain.all_concept_names()
            if n in self._wm._concepts
        ]

    def query(self, text: str, top_k: int = 5) -> list[QueryResult]:
        """Query within this domain's scope."""
        return self._wm.query(text, domain=self._domain.name, top_k=top_k)

    def compare(self, name_a: str, name_b: str) -> float:
        """Compare two concepts within this domain's context."""
        return self._wm.compare(name_a, name_b, domain=self._domain.name)

    def zoom(self, child_domain: str) -> ScopedView:
        """Zoom deeper into a child domain."""
        for child in self._domain.children:
            if child.name == child_domain:
                return ScopedView(self._wm, child)
        raise KeyError(
            f"'{child_domain}' is not a child of '{self._domain.name}'. "
            f"Children: {[c.name for c in self._domain.children]}"
        )


class WorldModel:
    """Multi-context hierarchical embedding engine.

    Models how humans organize knowledge: the same concept occupies
    different positions in semantic space depending on which domain
    or scope you're viewing it from.

    Usage:
        wm = WorldModel()
        wm.add_domain("traffic", "road traffic, driving, and road safety")
        wm.add_domain("food", "food, cooking, and cuisine")
        wm.add_concept("red", "the color red", domains=["traffic", "food"])
        wm.add_concept("stop", "cease movement", domains=["traffic"])
        wm.add_concept("tomato", "a red fruit", domains=["food"])

        # "red" near "stop" in traffic context
        wm.query("red", domain="traffic")

        # "red" near "tomato" in food context
        wm.query("red", domain="food")
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._embedder = EmbeddingProvider(model_name)
        self._store = VectorStore()
        self._concepts: dict[str, Concept] = {}
        self._domains: dict[str, Domain] = {}
        self._drift_tracker = DriftTracker()
        self._drift_history: list[dict] = []  # for persistence

    # ── Domain management ──────────────────────────────────────────

    def add_domain(
        self,
        name: str,
        description: str,
        parent: str | None = None,
    ) -> Domain:
        """Register a domain (scope/context frame).

        Args:
            name: Unique identifier for the domain.
            description: Human-readable description used in context conditioning.
            parent: Name of parent domain for hierarchy (optional).
        """
        domain = Domain(name=name, description=description)

        if parent is not None:
            parent_domain = self._domains.get(parent)
            if parent_domain is None:
                raise KeyError(f"Parent domain '{parent}' does not exist")
            parent_domain.add_child(domain)

        self._domains[name] = domain
        return domain

    def get_domain(self, name: str) -> Domain:
        return self._domains[name]

    # ── Concept management ─────────────────────────────────────────

    def add_concept(
        self,
        name: str,
        description: str = "",
        domains: list[str] | None = None,
        metadata: dict | None = None,
    ) -> Concept:
        """Add a concept to the World Model.

        Computes base embedding immediately. Domain-conditioned embeddings
        are computed lazily on first query or can be forced with
        _ensure_context_embeddings().
        """
        domain_names = domains or []

        # Validate domains exist
        for d in domain_names:
            if d not in self._domains:
                raise KeyError(f"Domain '{d}' does not exist. Add it first.")

        concept = Concept(
            name=name,
            description=description,
            base_embedding=self._embedder.embed(
                f"{name}: {description}" if description else name
            ),
            domain_names=domain_names,
            metadata=metadata or {},
        )

        self._concepts[name] = concept
        self._store.add(name, concept.base_embedding, layer="__base__")

        # Register concept in each domain
        for d in domain_names:
            self._domains[d].concept_names.add(name)

        return concept

    def get_concept(self, name: str) -> Concept:
        return self._concepts[name]

    # ── Querying ───────────────────────────────────────────────────

    def query(
        self,
        text: str,
        domain: str | None = None,
        top_k: int = 5,
        exclude: list[str] | None = None,
    ) -> list[QueryResult]:
        """Find concepts most similar to text, optionally within a domain.

        When domain is specified:
        - The query text is re-embedded with domain context
        - Only concepts belonging to that domain are searched
        - Concept embeddings are domain-conditioned

        When domain is None:
        - Uses raw embedding
        - Searches across all concepts
        """
        exclude_set = set(exclude) if exclude else None

        if domain is None:
            query_vec = self._embedder.embed(text)
            results = self._store.search(
                query_vec,
                top_k=top_k,
                layer="__base__",
                exclude_names=exclude_set,
            )
            return [
                QueryResult(
                    concept=self._concepts[r.name],
                    score=r.score,
                    domain=None,
                )
                for r in results
            ]

        # Domain-scoped query
        dom = self._domains.get(domain)
        if dom is None:
            raise KeyError(f"Domain '{domain}' does not exist")

        self._ensure_domain_layer(domain)

        context = dom.context_string()
        query_vec = self._embedder.embed_in_context(text, context)

        concept_names = dom.all_concept_names()
        results = self._store.search(
            query_vec,
            top_k=top_k,
            layer=f"domain:{domain}",
            filter_names=concept_names,
            exclude_names=exclude_set,
        )
        return [
            QueryResult(
                concept=self._concepts[r.name],
                score=r.score,
                domain=domain,
            )
            for r in results
        ]

    def compare(
        self,
        name_a: str,
        name_b: str,
        domain: str | None = None,
    ) -> float:
        """Compute similarity between two concepts.

        If domain is given, uses domain-conditioned embeddings.
        Otherwise uses base embeddings.
        """
        a = self._concepts[name_a]
        b = self._concepts[name_b]

        if domain is None:
            return self._embedder.similarity(a.base_embedding, b.base_embedding)

        self._ensure_domain_layer(domain)
        layer = f"domain:{domain}"
        vec_a = self._store.get_vector(name_a, layer)
        vec_b = self._store.get_vector(name_b, layer)

        if vec_a is None or vec_b is None:
            raise KeyError(
                f"One of '{name_a}', '{name_b}' has no embedding in domain '{domain}'"
            )

        return self._embedder.similarity(vec_a, vec_b)

    # ── Scoped views ───────────────────────────────────────────────

    def zoom(self, domain: str) -> ScopedView:
        """Get a scoped view restricted to a domain.

        All queries through the returned view use the domain's context
        automatically.
        """
        dom = self._domains.get(domain)
        if dom is None:
            raise KeyError(f"Domain '{domain}' does not exist")
        return ScopedView(self, dom)

    # ── Auto-integration ───────────────────────────────────────────

    def integrate(
        self,
        name: str,
        description: str = "",
        similarity_threshold: float = 0.3,
        metadata: dict | None = None,
    ) -> Concept:
        """Add a concept and auto-assign it to relevant domains.

        Compares the concept's embedding against each domain's description
        embedding and assigns it to domains where similarity exceeds
        the threshold.
        """
        text = f"{name}: {description}" if description else name
        embedding = self._embedder.embed(text)

        matched_domains: list[str] = []
        for dname, dom in self._domains.items():
            dom_embedding = self._embedder.embed(dom.description)
            sim = self._embedder.similarity(embedding, dom_embedding)
            if sim >= similarity_threshold:
                matched_domains.append(dname)

        return self.add_concept(
            name, description, domains=matched_domains, metadata=metadata
        )

    # ── Concept updates (with drift tracking) ──────────────────────

    def update_concept(
        self,
        name: str,
        description: str | None = None,
        add_domains: list[str] | None = None,
        remove_domains: list[str] | None = None,
    ) -> Concept:
        """Update a concept and track how its embedding drifts.

        Any change to description or domain membership triggers
        re-embedding.  The drift tracker records how far the concept
        moved in embedding space, which tells you how significantly
        the new information changed its meaning.

        Args:
            name: Concept to update.
            description: New description (re-embeds if changed).
            add_domains: Domains to add the concept to.
            remove_domains: Domains to remove the concept from.
        """
        concept = self._concepts[name]
        old_base = concept.base_embedding.copy()

        changed = False

        if description is not None and description != concept.description:
            concept.description = description
            changed = True

        if add_domains:
            for d in add_domains:
                if d not in self._domains:
                    raise KeyError(f"Domain '{d}' does not exist")
                if d not in concept.domain_names:
                    concept.domain_names.append(d)
                    self._domains[d].concept_names.add(name)
            changed = True

        if remove_domains:
            for d in remove_domains:
                if d in concept.domain_names:
                    concept.domain_names.remove(d)
                if d in self._domains:
                    self._domains[d].concept_names.discard(name)
            changed = True

        if changed:
            # Re-embed base
            new_base = self._embedder.embed(concept.embedding_text)
            concept.base_embedding = new_base
            self._store.add(name, new_base, layer="__base__")

            # Track drift
            record = self._drift_tracker.record_drift(
                name, None, old_base, new_base, event="update"
            )
            self._drift_history.append({
                "concept": name,
                "domain": None,
                "timestamp": record.timestamp,
                "magnitude": record.magnitude,
                "event": "update",
            })

            # Invalidate cached domain layers that include this concept
            for dname in concept.domain_names:
                layer = f"domain:{dname}"
                old_vec = self._store.get_vector(name, layer)
                if old_vec is not None:
                    context = self._domains[dname].context_string()
                    new_vec = self._embedder.embed_in_context(
                        concept.embedding_text, context
                    )
                    self._drift_tracker.record_drift(
                        name, dname, old_vec, new_vec, event="update"
                    )
                    concept.set_context_embedding(dname, new_vec)
                    self._store.add(name, new_vec, layer=layer)

        return concept

    # ── Drift tracking ────────────────────────────────────────────

    def drift_report(
        self, concept_name: str | None = None
    ) -> list[DriftReport]:
        """Get drift reports showing how concepts have shifted over time.

        Args:
            concept_name: Report for one concept, or None for all.
        """
        return self._drift_tracker.report(concept_name)

    def concept_stability(self, concept_name: str) -> float:
        """How stable is a concept? 1.0 = stable, 0.0 = volatile."""
        return self._drift_tracker.concept_stability(concept_name)

    # ── Domain inference ──────────────────────────────────────────

    def infer_domains(
        self, text: str, top_k: int | None = None
    ) -> list:
        """Auto-detect which domains a text activates.

        Returns DomainActivation objects sorted by activation strength.
        """
        from .inference import DomainInference
        inferrer = DomainInference(self)
        return inferrer.infer(text, top_k=top_k)

    def blended_query(
        self,
        text: str,
        top_k: int = 5,
        activation_threshold: float = 0.1,
    ) -> list:
        """Query across multiple auto-detected domains, weighted by activation.

        Mimics how humans process ambiguous inputs that span multiple
        frames simultaneously.
        """
        from .inference import DomainInference
        inferrer = DomainInference(self)
        return inferrer.blended_query(text, top_k, activation_threshold)

    # ── Cross-domain analysis ─────────────────────────────────────

    def domain_similarity(self, domain_a: str, domain_b: str):
        """Compare structural similarity between two domains."""
        from .analysis import CrossDomainAnalyzer
        return CrossDomainAnalyzer(self).domain_similarity(domain_a, domain_b)

    def find_analogies(
        self, domain_a: str, domain_b: str, top_k: int = 5
    ) -> list:
        """Find structural analogies between two domains."""
        from .analysis import CrossDomainAnalyzer
        return CrossDomainAnalyzer(self).find_analogies(domain_a, domain_b, top_k)

    def detect_anomalies(
        self, text: str, stated_domain: str, threshold: float = 0.3
    ) -> list:
        """Detect concepts that seem out of place in a domain context."""
        from .analysis import CrossDomainAnalyzer
        return CrossDomainAnalyzer(self).detect_anomalies(text, stated_domain, threshold)

    # ── Persistence ───────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save this world model to disk."""
        from .persistence import save
        save(self, path)

    @classmethod
    def load(cls, path: str, model_name: str | None = None) -> "WorldModel":
        """Load a world model from disk."""
        from .persistence import load
        return load(path, model_name)

    # ── Internals ──────────────────────────────────────────────────

    def _ensure_domain_layer(self, domain: str) -> None:
        """Lazily compute context-conditioned embeddings for all
        concepts in a domain.

        This is where the "magic" happens: each concept is re-embedded
        with the domain's context string prepended, producing a new
        vector that captures what that concept means *within this scope*.

        For example, in the traffic domain with context string
        "road traffic, driving, vehicles, traffic signals, and road safety",
        the concept "red: the color red" gets embedded as:
          "In the context of road traffic, driving, ...: red: the color red"

        This shifts its position in embedding space to be closer to
        "stop", "danger", "light" -- the traffic-relevant neighbors --
        and farther from "tomato", "anger", etc.

        Embeddings are cached in both the Concept object and the
        VectorStore layer so this only runs once per domain.
        """
        layer = f"domain:{domain}"
        if self._store.has_layer(layer):
            return

        dom = self._domains[domain]
        context = dom.context_string()

        for cname in dom.all_concept_names():
            concept = self._concepts.get(cname)
            if concept is None:
                continue

            vec = self._embedder.embed_in_context(
                concept.embedding_text, context
            )
            concept.set_context_embedding(domain, vec)
            self._store.add(cname, vec, layer=layer)
