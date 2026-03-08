"""WorldModel - Multi-context hierarchical embedding engine."""

from .concept import Concept
from .domain import Domain
from .drift import DriftTracker, DriftRecord, DriftReport
from .embeddings import EmbeddingProvider
from .inference import DomainInference, DomainActivation, BlendedQueryResult
from .analysis import CrossDomainAnalyzer, Analogy, DomainSimilarityMap, AnomalyResult
from .memory_engine import MemoryEngine, Memory, RecallResult, Insight
from .model import WorldModel, ScopedView, QueryResult
from .store import VectorStore, SearchResult

__all__ = [
    # Core
    "WorldModel",
    "ScopedView",
    "QueryResult",
    "Concept",
    "Domain",
    "EmbeddingProvider",
    "VectorStore",
    "SearchResult",
    # Drift tracking
    "DriftTracker",
    "DriftRecord",
    "DriftReport",
    # Domain inference
    "DomainInference",
    "DomainActivation",
    "BlendedQueryResult",
    # Cross-domain analysis
    "CrossDomainAnalyzer",
    "Analogy",
    "DomainSimilarityMap",
    "AnomalyResult",
    # Memory engine
    "MemoryEngine",
    "Memory",
    "RecallResult",
    "Insight",
]
