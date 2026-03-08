"""Engram - Contextual Memory for AI Agents.

Engram is the product layer built on WorldModel. It provides
context-dependent memory that understands the same information
means different things in different contexts.

    from engram import Engram

    e = Engram()
    e.define_domain("work", "professional work and projects")
    e.define_domain("personal", "personal life and hobbies")
    e.ingest("John leads the backend team")
    e.recall("Tell me about John", context="work meeting")
"""

from worldmodel.memory_engine import MemoryEngine as Engram
from worldmodel.memory_engine import Memory, RecallResult, Insight

__all__ = ["Engram", "Memory", "RecallResult", "Insight"]
