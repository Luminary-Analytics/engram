from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .model import WorldModel


@dataclass
class DriftRecord:
    """A single recorded shift in a concept's embedding position."""

    concept: str
    domain: str | None
    timestamp: float
    magnitude: float
    event: str  # what caused the drift (e.g. "description_update", "domain_added")


@dataclass
class DriftReport:
    """Summary of how concepts have shifted over time."""

    concept: str
    total_drift: float  # cumulative magnitude across all events
    records: list[DriftRecord]
    biggest_shift_domain: str | None  # domain where the largest single shift occurred
    biggest_shift_magnitude: float


class DriftTracker:
    """Tracks how concept embeddings shift over time.

    When a concept's description changes, when it joins a new domain,
    or when domain context is modified, the concept's embedding moves
    in vector space.  This tracker records those movements so you can
    see how knowledge is evolving -- which concepts are stabilizing
    and which are still in flux.

    This is analogous to how human understanding of a concept
    solidifies over time: initially "quantum" might drift a lot as
    you learn more, then settle into a stable position once your
    understanding matures.
    """

    def __init__(self) -> None:
        self._history: list[dict] = []

    @property
    def records(self) -> list[dict]:
        return list(self._history)

    def record_drift(
        self,
        concept_name: str,
        domain: str | None,
        old_vec: np.ndarray,
        new_vec: np.ndarray,
        event: str = "",
    ) -> DriftRecord:
        """Record a concept embedding shift.

        Args:
            concept_name: Which concept moved.
            domain: Which domain context (None for base embedding).
            old_vec: Previous embedding vector.
            new_vec: New embedding vector.
            event: What caused the change.

        Returns:
            The recorded DriftRecord.
        """
        # Magnitude = 1 - cosine_similarity (0 = no change, 2 = full reversal)
        cos_sim = float(np.dot(old_vec, new_vec))
        magnitude = 1.0 - cos_sim

        record = DriftRecord(
            concept=concept_name,
            domain=domain,
            timestamp=time.time(),
            magnitude=magnitude,
            event=event,
        )

        self._history.append({
            "concept": concept_name,
            "domain": domain,
            "timestamp": record.timestamp,
            "magnitude": magnitude,
            "event": event,
        })

        return record

    def report(self, concept_name: str | None = None) -> list[DriftReport]:
        """Generate drift reports for one or all concepts.

        Args:
            concept_name: If given, report only for this concept.
                If None, report for all concepts that have drift history.

        Returns:
            List of DriftReport objects, sorted by total drift descending.
        """
        # Group by concept
        by_concept: dict[str, list[dict]] = {}
        for rec in self._history:
            if concept_name and rec["concept"] != concept_name:
                continue
            by_concept.setdefault(rec["concept"], []).append(rec)

        reports: list[DriftReport] = []
        for cname, recs in by_concept.items():
            total = sum(r["magnitude"] for r in recs)

            # Find biggest single shift
            biggest = max(recs, key=lambda r: r["magnitude"])

            records = [
                DriftRecord(
                    concept=r["concept"],
                    domain=r["domain"],
                    timestamp=r["timestamp"],
                    magnitude=r["magnitude"],
                    event=r["event"],
                )
                for r in recs
            ]

            reports.append(DriftReport(
                concept=cname,
                total_drift=total,
                records=records,
                biggest_shift_domain=biggest["domain"],
                biggest_shift_magnitude=biggest["magnitude"],
            ))

        reports.sort(key=lambda r: r.total_drift, reverse=True)
        return reports

    def concept_stability(self, concept_name: str) -> float:
        """Return a 0-1 stability score for a concept.

        1.0 = perfectly stable (no drift recorded)
        0.0 = highly unstable (large cumulative drift)

        Stability is computed as: 1 / (1 + total_drift)
        """
        total = sum(
            r["magnitude"]
            for r in self._history
            if r["concept"] == concept_name
        )
        return 1.0 / (1.0 + total)
