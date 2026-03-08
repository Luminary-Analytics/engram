"""Engram REST API Server.

A FastAPI server that wraps the MemoryEngine, providing the
interface contract for the future cloud service.

Run locally:
    python -m engram.server
    # or
    uvicorn engram.server:app --reload

Endpoints:
    POST /domains          -- define a domain
    POST /ingest           -- absorb a memory
    POST /recall           -- context-dependent retrieval
    POST /consolidate      -- run memory consolidation cycle
    DELETE /memories/{key} -- forget a specific memory
    GET  /reflect          -- generate insights
    GET  /stats            -- memory statistics
    POST /save             -- persist to disk
    POST /load             -- load from disk
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from worldmodel.memory_engine import MemoryEngine


# ── Request/Response models ───────────────────────────────────

class DomainRequest(BaseModel):
    name: str
    description: str
    parent: str | None = None

class IngestRequest(BaseModel):
    content: str
    source: str = "api"
    key: str | None = None
    domains: list[str] | None = None
    tags: dict[str, Any] | None = None
    domain_threshold: float = 0.25

class RecallRequest(BaseModel):
    query: str
    context: str | None = None
    top_k: int = 5
    min_strength: float = 0.1

class SaveRequest(BaseModel):
    path: str

class LoadRequest(BaseModel):
    path: str

class MemoryResponse(BaseModel):
    key: str
    content: str
    domains: list[str]
    strength: float
    access_count: int

class RecallResponse(BaseModel):
    key: str
    content: str
    relevance: float
    active_domain: str | None
    strength: float
    access_count: int
    explanation: str

class InsightResponse(BaseModel):
    type: str
    description: str
    related_memories: list[str]
    confidence: float
    domains: list[str]

class StatsResponse(BaseModel):
    total_memories: int
    domains: dict[str, int]
    avg_strength: float
    strongest: str | None
    weakest: str | None


# ── Application ───────────────────────────────────────────────

engine: MemoryEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = MemoryEngine()

    # Auto-load if ENGRAM_DATA_PATH is set and exists
    data_path = os.environ.get("ENGRAM_DATA_PATH")
    if data_path and os.path.exists(os.path.join(data_path, "manifest.json")):
        engine = MemoryEngine.load(data_path)
        print(f"Engram: Loaded {len(engine._memories)} memories from {data_path}")
    else:
        print("Engram: Started with empty memory")

    yield

    # Auto-save on shutdown if ENGRAM_DATA_PATH is set
    if data_path and engine:
        engine.save(data_path)
        print(f"Engram: Saved {len(engine._memories)} memories to {data_path}")


app = FastAPI(
    title="Engram",
    description="Contextual Memory for AI Agents",
    version="0.1.0",
    lifespan=lifespan,
)


def get_engine() -> MemoryEngine:
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return engine


# ── Endpoints ─────────────────────────────────────────────────

@app.post("/domains", status_code=201)
def create_domain(req: DomainRequest):
    """Define a new domain (context frame)."""
    e = get_engine()
    try:
        e.define_domain(req.name, req.description, parent=req.parent)
    except KeyError as ex:
        raise HTTPException(status_code=400, detail=str(ex))
    return {"status": "created", "domain": req.name}


@app.post("/ingest", response_model=MemoryResponse)
def ingest(req: IngestRequest):
    """Absorb a piece of information into memory."""
    e = get_engine()
    try:
        mem = e.ingest(
            content=req.content,
            source=req.source,
            key=req.key,
            domains=req.domains,
            tags=req.tags,
            domain_threshold=req.domain_threshold,
        )
    except KeyError as ex:
        raise HTTPException(status_code=400, detail=str(ex))

    return MemoryResponse(
        key=mem.key,
        content=mem.content,
        domains=mem.domains,
        strength=mem.strength,
        access_count=mem.access_count,
    )


@app.post("/recall", response_model=list[RecallResponse])
def recall(req: RecallRequest):
    """Retrieve memories shaped by conversational context."""
    e = get_engine()
    results = e.recall(
        query=req.query,
        context=req.context,
        top_k=req.top_k,
        min_strength=req.min_strength,
    )
    return [
        RecallResponse(
            key=r.memory.key,
            content=r.memory.content,
            relevance=round(r.relevance, 4),
            active_domain=r.active_domain,
            strength=round(r.memory.strength, 4),
            access_count=r.memory.access_count,
            explanation=r.explanation,
        )
        for r in results
    ]


@app.post("/consolidate")
def consolidate():
    """Run a memory consolidation cycle (strengthen/decay)."""
    e = get_engine()
    result = e.consolidate()
    return result


@app.delete("/memories/{key}")
def forget(key: str):
    """Forget a specific memory."""
    e = get_engine()
    if e.forget(key):
        return {"status": "forgotten", "key": key}
    raise HTTPException(status_code=404, detail=f"Memory '{key}' not found")


@app.get("/reflect", response_model=list[InsightResponse])
def reflect():
    """Analyze memory structure for insights."""
    e = get_engine()
    insights = e.reflect()
    return [
        InsightResponse(
            type=i.type,
            description=i.description,
            related_memories=i.related_memories,
            confidence=round(i.confidence, 4),
            domains=i.domains,
        )
        for i in insights
    ]


@app.get("/stats", response_model=StatsResponse)
def stats():
    """Get memory statistics."""
    e = get_engine()
    s = e.stats()
    return StatsResponse(**s)


@app.post("/save")
def save(req: SaveRequest):
    """Persist memory to disk."""
    e = get_engine()
    e.save(req.path)
    return {"status": "saved", "path": req.path}


@app.post("/load")
def load(req: LoadRequest):
    """Load memory from disk."""
    global engine
    try:
        engine = MemoryEngine.load(req.path)
    except Exception as ex:
        raise HTTPException(status_code=400, detail=str(ex))
    return {"status": "loaded", "memories": len(engine._memories)}


# ── Run ───────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8420)
