from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .model import WorldModel


@dataclass
class Memory:
    """A single memory with source context and access tracking."""

    key: str  # unique identifier (auto-generated or user-provided)
    content: str  # the actual memory text
    source: str  # where this memory came from (e.g. "conversation", "observation")
    domains: list[str]  # which domains this memory belongs to
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    strength: float = 1.0  # decays over time, strengthens on access
    tags: dict[str, Any] = field(default_factory=dict)


@dataclass
class RecallResult:
    """A memory retrieved with contextual relevance scoring."""

    memory: Memory
    relevance: float  # similarity score in the active context
    active_domain: str | None  # which domain was used for retrieval
    explanation: str  # why this memory was recalled


@dataclass
class Insight:
    """An insight generated from analyzing the memory structure."""

    type: str  # "connection", "gap", "pattern", "anomaly", "suggestion"
    description: str
    related_memories: list[str]  # memory keys involved
    confidence: float
    domains: list[str]


class MemoryEngine:
    """Contextual memory layer for AI agents.

    Unlike flat memory stores (Mem0, Zep, LangChain memory), this
    engine understands that the same fact means different things in
    different contexts.  "John" in a work context retrieves project
    details; "John" in a personal context retrieves that he likes
    hiking.

    The engine provides five core operations:

    1. INGEST  -- absorb information, auto-detect domains, store as
                  structured concepts in the world model
    2. RECALL  -- retrieve memories contextually, using the current
                  conversation topic to activate the right domains
    3. CONSOLIDATE -- merge related memories, strengthen frequently
                  accessed ones, let unused ones decay
    4. FORGET  -- explicitly remove memories or let them decay to zero
    5. REFLECT -- analyze the knowledge structure to surface insights,
                  connections, gaps, and anomalies

    Usage:
        engine = MemoryEngine()
        engine.define_domain("work", "professional work, projects, colleagues")
        engine.define_domain("personal", "personal life, hobbies, family")

        engine.ingest("John leads the backend team at work", source="conversation")
        engine.ingest("John loves hiking on weekends", source="conversation")

        # Same query, different context -> different memories
        engine.recall("Tell me about John", context="work meeting")
        engine.recall("Tell me about John", context="weekend plans")
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._world_model = WorldModel(model_name)
        self._memories: dict[str, Memory] = {}
        self._memory_counter: int = 0
        self._decay_rate: float = 0.01  # strength lost per consolidation cycle
        self._strengthen_amount: float = 0.2  # strength gained per access
        self._content_hashes: dict[str, str] = {}  # hash -> memory key (dedup)

    @property
    def world_model(self) -> WorldModel:
        """Access the underlying WorldModel for advanced operations."""
        return self._world_model

    # ── Domain setup ──────────────────────────────────────────────

    def define_domain(
        self,
        name: str,
        description: str,
        parent: str | None = None,
    ) -> None:
        """Define a domain (context frame) for organizing memories.

        Domains should represent distinct contexts in which the same
        information might have different relevance or meaning.

        Examples:
            define_domain("work", "professional work, projects, meetings")
            define_domain("personal", "personal life, family, hobbies")
            define_domain("health", "health, fitness, medical, wellness")
        """
        self._world_model.add_domain(name, description, parent=parent)

    # ── Ingest ────────────────────────────────────────────────────

    def ingest(
        self,
        content: str,
        source: str = "conversation",
        key: str | None = None,
        domains: list[str] | None = None,
        tags: dict[str, Any] | None = None,
        domain_threshold: float = 0.25,
    ) -> Memory:
        """Absorb a piece of information into memory.

        Extracts the core concept, auto-detects relevant domains
        (or uses explicit ones), and stores it in the world model
        with full contextual embeddings.

        Exact-duplicate detection: if an auto-keyed memory with
        identical content already exists, the existing memory is
        strengthened instead of creating a duplicate.

        Args:
            content: The information to remember.
            source: Where this came from ("conversation", "observation", etc.)
            key: Optional explicit key.  Auto-generated if not provided.
            domains: Explicit domain list.  Auto-detected if not provided.
            tags: Arbitrary metadata tags.
            domain_threshold: Similarity threshold for auto domain detection.

        Returns:
            The created Memory object.
        """
        # Generate key
        user_provided_key = key is not None

        # Near-duplicate detection via content hash.
        # Check before generating key so counter doesn't increment for dupes.
        if not user_provided_key and self._memories:
            content_hash = hashlib.sha256(content.encode()).hexdigest()
            dup_key = self._content_hashes.get(content_hash)
            if dup_key and dup_key in self._memories:
                existing = self._memories[dup_key]
                existing.last_accessed = time.time()
                existing.access_count += 1
                existing.strength = min(
                    1.0, existing.strength + self._strengthen_amount
                )
                if tags:
                    existing.tags.update(tags)
                return existing

        if key is None:
            self._memory_counter += 1
            key = f"mem_{self._memory_counter:04d}"

        # Auto-detect domains if not specified
        if domains is None:
            activations = self._world_model.infer_domains(content)
            domains = [
                a.domain for a in activations
                if a.score >= domain_threshold
            ]
            # Always assign to at least one domain (the top one)
            if not domains and activations:
                domains = [activations[0].domain]

        # Check if this memory updates an existing concept (explicit key match)
        if key in self._memories:
            # Update existing memory -- track drift
            old_memory = self._memories[key]
            self._world_model.update_concept(
                key,
                description=content,
                add_domains=[d for d in domains if d not in old_memory.domains],
            )
            old_memory.content = content
            old_memory.domains = domains
            old_memory.last_accessed = time.time()
            old_memory.access_count += 1
            old_memory.strength = min(1.0, old_memory.strength + self._strengthen_amount)
            if tags:
                old_memory.tags.update(tags)
            return old_memory

        # New memory -- add to world model
        concept = self._world_model.add_concept(
            name=key,
            description=content,
            domains=domains,
            metadata={"source": source, **(tags or {})},
        )

        memory = Memory(
            key=key,
            content=content,
            source=source,
            domains=domains,
            tags=tags or {},
        )
        self._memories[key] = memory

        # Track content hash for dedup
        if not user_provided_key:
            content_hash = hashlib.sha256(content.encode()).hexdigest()
            self._content_hashes[content_hash] = key

        return memory

    # ── Batch ingest ──────────────────────────────────────────────

    def ingest_batch(
        self,
        items: list[dict[str, Any]],
        source: str = "batch",
        default_tags: dict[str, Any] | None = None,
    ) -> list[Memory]:
        """Ingest multiple memories in a single call.

        Each item should have at least a 'content' key.  Optional keys:
        'source', 'key', 'domains', 'tags'.

        Args:
            items: List of dicts with memory data.
            source: Default source if not specified per-item.
            default_tags: Tags applied to every item (item tags override).

        Returns:
            List of created Memory objects.
        """
        memories: list[Memory] = []
        for item in items:
            tags = {**(default_tags or {}), **(item.get("tags", {}))}
            mem = self.ingest(
                content=item["content"],
                source=item.get("source", source),
                key=item.get("key"),
                domains=item.get("domains"),
                tags=tags,
            )
            memories.append(mem)
        return memories

    # ── Recall ────────────────────────────────────────────────────

    def recall(
        self,
        query: str,
        context: str | None = None,
        top_k: int = 5,
        min_strength: float = 0.1,
    ) -> list[RecallResult]:
        """Retrieve memories relevant to a query, shaped by context.

        This is the core differentiator: the same query returns
        different memories depending on the conversational context.

        "Tell me about John" in a work meeting context retrieves
        work-related John memories.  In a weekend planning context,
        it retrieves personal John memories.

        Args:
            query: What to search for.
            context: Current conversational context (used for domain
                inference).  If None, searches globally.
            top_k: Number of memories to return.
            min_strength: Skip memories below this strength threshold.

        Returns:
            List of RecallResult objects with contextual relevance scores.
        """
        # Filter to memories above strength threshold
        active_keys = {
            k for k, m in self._memories.items()
            if m.strength >= min_strength
        }

        if not active_keys:
            return []

        # Determine active domain from context
        active_domain: str | None = None
        if context is not None:
            activations = self._world_model.infer_domains(context)
            if activations and activations[0].score > 0.2:
                active_domain = activations[0].domain

        # Query the world model
        if active_domain:
            results = self._world_model.query(
                query,
                domain=active_domain,
                top_k=top_k * 2,  # over-fetch, then filter
            )
        else:
            results = self._world_model.query(
                query, top_k=top_k * 2,
            )

        # Map results back to memories, filter, and build RecallResults
        recall_results: list[RecallResult] = []
        for r in results:
            cname = r.concept.name
            if cname not in self._memories:
                continue
            if cname not in active_keys:
                continue

            memory = self._memories[cname]
            memory.last_accessed = time.time()
            memory.access_count += 1
            memory.strength = min(1.0, memory.strength + self._strengthen_amount)

            # Build explanation
            if active_domain:
                explanation = (
                    f"Retrieved in '{active_domain}' context "
                    f"(relevance={r.score:.2f}, strength={memory.strength:.2f})"
                )
            else:
                explanation = (
                    f"Retrieved globally "
                    f"(relevance={r.score:.2f}, strength={memory.strength:.2f})"
                )

            recall_results.append(RecallResult(
                memory=memory,
                relevance=r.score,
                active_domain=active_domain,
                explanation=explanation,
            ))

        # Sort by relevance * strength (strong memories rank higher)
        recall_results.sort(
            key=lambda r: r.relevance * r.memory.strength,
            reverse=True,
        )

        return recall_results[:top_k]

    # ── Consolidate ───────────────────────────────────────────────

    def consolidate(self) -> dict:
        """Run a consolidation cycle on all memories.

        This models how human memory works during sleep:
        - Frequently accessed memories get stronger
        - Unused memories decay
        - Very weak memories are candidates for forgetting

        Returns a summary of what changed.
        """
        decayed: list[str] = []
        forgotten: list[str] = []
        strong: list[str] = []

        now = time.time()

        for key, memory in list(self._memories.items()):
            # Time since last access (in hours, for meaningful decay)
            hours_since_access = (now - memory.last_accessed) / 3600

            # Decay based on time and inverse of access count
            # Frequently accessed memories decay slower
            access_factor = 1.0 / (1.0 + memory.access_count * 0.5)
            decay = self._decay_rate * hours_since_access * access_factor

            memory.strength = max(0.0, memory.strength - decay)

            if memory.strength <= 0.0:
                forgotten.append(key)
            elif memory.strength < 0.3:
                decayed.append(key)
            elif memory.strength > 0.8:
                strong.append(key)

        # Remove completely forgotten memories
        for key in forgotten:
            self.forget(key)

        return {
            "total_memories": len(self._memories),
            "strong": len(strong),
            "decayed": len(decayed),
            "forgotten": len(forgotten),
            "forgotten_keys": forgotten,
        }

    # ── Forget ────────────────────────────────────────────────────

    def forget(self, key: str) -> bool:
        """Explicitly remove a memory.

        Returns True if the memory existed and was removed.
        """
        if key not in self._memories:
            return False

        # Remove content hash entry
        mem = self._memories[key]
        content_hash = hashlib.sha256(mem.content.encode()).hexdigest()
        self._content_hashes.pop(content_hash, None)

        del self._memories[key]
        return True

    # ── Reflect ───────────────────────────────────────────────────

    def reflect(self) -> list[Insight]:
        """Analyze the memory structure to surface insights.

        Looks for:
        - CONNECTIONS: memories in different domains that are
          semantically similar (potential cross-domain insights)
        - GAPS: domains with very few memories (knowledge blind spots)
        - PATTERNS: clusters of strongly related memories
        - STABILITY: which areas of knowledge are settled vs. in flux

        Returns a list of Insight objects.
        """
        insights: list[Insight] = []

        if not self._memories:
            return insights

        # -- Cross-domain connections --
        # Find memories that are similar across different domains
        memory_keys = list(self._memories.keys())
        for i, key_a in enumerate(memory_keys):
            mem_a = self._memories[key_a]
            for key_b in memory_keys[i + 1:]:
                mem_b = self._memories[key_b]

                # Only interesting if they're in different domains
                shared_domains = set(mem_a.domains) & set(mem_b.domains)
                if shared_domains == set(mem_a.domains):
                    continue  # same domains, not a cross-domain connection

                # Check global similarity
                try:
                    sim = self._world_model.compare(key_a, key_b)
                except KeyError:
                    continue

                if sim > 0.5:
                    insights.append(Insight(
                        type="connection",
                        description=(
                            f"'{mem_a.content}' and '{mem_b.content}' "
                            f"are related (similarity={sim:.2f}) across "
                            f"domains {mem_a.domains} and {mem_b.domains}"
                        ),
                        related_memories=[key_a, key_b],
                        confidence=sim,
                        domains=list(set(mem_a.domains + mem_b.domains)),
                    ))

        # -- Knowledge gaps --
        # Find domains with few or no memories
        for dname, dom in self._world_model._domains.items():
            domain_memories = [
                k for k, m in self._memories.items()
                if dname in m.domains
            ]
            if len(domain_memories) < 2:
                insights.append(Insight(
                    type="gap",
                    description=(
                        f"Domain '{dname}' has only {len(domain_memories)} "
                        f"memories. This may be a knowledge blind spot."
                    ),
                    related_memories=domain_memories,
                    confidence=0.7,
                    domains=[dname],
                ))

        # -- Stability analysis --
        # Find concepts that have drifted significantly
        drift_reports = self._world_model.drift_report()
        for report in drift_reports:
            if report.concept in self._memories and report.total_drift > 0.5:
                mem = self._memories[report.concept]
                insights.append(Insight(
                    type="pattern",
                    description=(
                        f"Your understanding of '{mem.content}' has shifted "
                        f"significantly (drift={report.total_drift:.2f}). "
                        f"This concept is still evolving."
                    ),
                    related_memories=[report.concept],
                    confidence=min(1.0, report.total_drift),
                    domains=mem.domains,
                ))

        # Sort by confidence
        insights.sort(key=lambda i: i.confidence, reverse=True)
        return insights

    # ── Cross-engine recall ────────────────────────────────────────

    @staticmethod
    def recall_across(
        engines: list[tuple[str, "MemoryEngine"]],
        query: str,
        context: str | None = None,
        top_k: int = 5,
    ) -> list[RecallResult]:
        """Search across multiple MemoryEngine instances.

        Each engine is tagged with a project name so results carry
        attribution.

        Args:
            engines: List of (project_name, engine) tuples.
            query: What to search for.
            context: Conversational context for domain inference.
            top_k: Total results to return (merged across engines).

        Returns:
            Merged list of RecallResult sorted by relevance * strength.
        """
        all_results: list[RecallResult] = []
        for project_name, eng in engines:
            results = eng.recall(query, context=context, top_k=top_k)
            for r in results:
                r.memory.tags["_source_project"] = project_name
                r.explanation = f"[{project_name}] {r.explanation}"
                all_results.append(r)

        all_results.sort(
            key=lambda r: r.relevance * r.memory.strength,
            reverse=True,
        )
        return all_results[:top_k]

    # ── Re-embedding ────────────────────────────────────────────

    def reembed_all(self) -> dict:
        """Re-embed all memories using the current model.

        Call this after switching to a new embedding model to update
        all existing memories to the new vector space.

        Returns:
            Summary dict with count and timing.
        """
        import time as _time

        start = _time.time()
        total = len(self._memories)

        for key, memory in self._memories.items():
            self._world_model.update_concept(key, description=memory.content)

        # Clear stale domain layers (they were built with old embeddings)
        stale_layers = [
            k for k in self._world_model._store._layers
            if k != "__base__"
        ]
        for layer in stale_layers:
            del self._world_model._store._layers[layer]

        elapsed = _time.time() - start
        return {"reembedded": total, "elapsed_seconds": round(elapsed, 2)}

    # ── Diagnostics ───────────────────────────────────────────────

    def stats(self) -> dict:
        """Return summary statistics about the memory store."""
        domain_counts: dict[str, int] = {}
        for mem in self._memories.values():
            for d in mem.domains:
                domain_counts[d] = domain_counts.get(d, 0) + 1

        strengths = [m.strength for m in self._memories.values()]
        avg_strength = sum(strengths) / len(strengths) if strengths else 0

        return {
            "total_memories": len(self._memories),
            "domains": domain_counts,
            "avg_strength": round(avg_strength, 3),
            "strongest": max(self._memories.values(), key=lambda m: m.strength).key
            if self._memories else None,
            "weakest": min(self._memories.values(), key=lambda m: m.strength).key
            if self._memories else None,
        }

    # ── Persistence ───────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save the entire memory engine to disk."""
        import json
        from pathlib import Path

        p = Path(path)
        self._world_model.save(path)

        # Save memory metadata alongside the world model
        memories_data = {}
        for key, mem in self._memories.items():
            memories_data[key] = {
                "content": mem.content,
                "source": mem.source,
                "domains": mem.domains,
                "created_at": mem.created_at,
                "last_accessed": mem.last_accessed,
                "access_count": mem.access_count,
                "strength": mem.strength,
                "tags": mem.tags,
            }

        with open(p / "memories.json", "w", encoding="utf-8") as f:
            json.dump({
                "memory_counter": self._memory_counter,
                "memories": memories_data,
            }, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str, model_name: str | None = None) -> "MemoryEngine":
        """Load a memory engine from disk."""
        import json
        from pathlib import Path

        p = Path(path)

        engine = cls.__new__(cls)
        engine._world_model = WorldModel.load(path, model_name)
        engine._decay_rate = 0.01
        engine._strengthen_amount = 0.2

        with open(p / "memories.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        engine._memory_counter = data["memory_counter"]
        engine._memories = {}
        engine._content_hashes = {}

        for key, md in data["memories"].items():
            mem = Memory(
                key=key,
                content=md["content"],
                source=md["source"],
                domains=md["domains"],
                created_at=md["created_at"],
                last_accessed=md["last_accessed"],
                access_count=md["access_count"],
                strength=md["strength"],
                tags=md.get("tags", {}),
            )
            engine._memories[key] = mem

            # Rebuild content hash index (only for auto-keyed memories)
            if key.startswith("mem_"):
                h = hashlib.sha256(md["content"].encode()).hexdigest()
                engine._content_hashes[h] = key

        return engine
