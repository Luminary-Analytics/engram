# Engram - Development Guide

## Project
Engram is a contextual memory engine for AI agents. The core insight: the same query returns different memories depending on the current conversational context, just like human memory.

## Architecture
- `worldmodel/` - Core engine (context-conditioned re-embedding with sentence-transformers)
- `engram/` - Product layer (MCP server, REST API, framework integrations)
- `examples/` - Demos showing context-dependent recall

## Key patterns
- All embeddings use `all-MiniLM-L6-v2` (local, ~80MB, 384-dim)
- Context conditioning: prepend domain description to text before embedding
- Domain layers are computed lazily on first query, then cached
- MemoryEngine wraps WorldModel with strength/decay lifecycle
- Windows environment: avoid Unicode box-drawing chars in print output (cp1252)

## Testing
Run demos to verify: `python examples/demo.py`, `python examples/demo_memory.py`

## Memory (Engram MCP)
When working on this project, use the Engram MCP tools:
- Use `engram_recall` at session start to check for relevant project context
- Use `engram_remember` when discovering codebase patterns, fixing bugs, or making decisions
- Always pass a descriptive `context` parameter to `engram_recall` for domain-aware retrieval
