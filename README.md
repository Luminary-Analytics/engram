# Engram

Contextual memory for AI agents. The same query returns different memories depending on conversational context -- just like human recall.

```bash
pip install pyengram
```

## Why Engram?

Current AI memory (Mem0, Zep, LangChain) stores flat key-value pairs. Ask "tell me about John" and you get the same answer whether you're in a code review or planning a weekend trip.

Engram understands context. "John" in a work context returns "leads the backend team." In a personal context, "loves hiking on weekends." Same query, different context, different memories.

## Quick Start: Claude Code MCP

Add Engram to Claude Code in one command:

```bash
python -m pip install "pyengram[mcp]" "mcp>=1.26,<2"
claude mcp add engram -e ENGRAM_DATA_PATH=~/.engram/memory -- python -m engram.mcp_server --swe
```

Restart Claude Code. Engram auto-detects your project, loads SWE-optimized domains, and provides 12 tools that Claude uses automatically via server-provided instructions.

## MCP Tools

| Tool | Description |
|------|-------------|
| `engram_remember` | Store information with auto domain detection |
| `engram_recall` | Context-aware memory retrieval |
| `engram_forget` | Remove a specific memory |
| `engram_reflect` | Analyze memory for connections, gaps, patterns |
| `engram_define_domain` | Create a new knowledge domain |
| `engram_stats` | Memory store statistics |
| `engram_session_summary` | Batch-store session knowledge (end of session) |
| `engram_recall_global` | Search across ALL projects |
| `engram_reembed` | Re-embed after model upgrade |
| `engram_index_codebase` | Index project structure, classes, functions |
| `engram_share` | Share knowledge with team (git-tracked) |
| `engram_team_sync` | Pull team knowledge into local memory |

## Features

### Context-Aware Recall

The core differentiator. Same query, different results based on context:

```python
engine.recall("What about the migration?", context="debugging a production issue")
# -> "The auth service migration caused 401 errors last Tuesday"

engine.recall("What about the migration?", context="planning next sprint")
# -> "Database migration to Postgres is scheduled for Q2"
```

### Automatic Deduplication

Calling `remember("we use Postgres")` five times creates one memory, not five. Content hashing ensures no duplicates while strengthening repeated knowledge.

### Cross-Project Search

Solved a tricky bug in project A? Engram finds that memory when you hit a similar issue in project B.

```bash
# Searches all registered projects under ~/.engram/projects/
engram_recall_global(query="connection pool exhaustion", context="debugging")
```

### Codebase Indexing

One call indexes your entire project -- file structure, Python classes/functions (via AST), key config files, dependencies, and CI/CD pipelines.

```bash
engram_index_codebase(project_path="/path/to/project")
```

### Team Memory

Share architectural decisions and conventions with your team via a git-tracked JSON file:

```bash
engram_share(content="We chose Postgres for ACID compliance", category="decision")
# Creates .engram/team_memory.json -- commit and push to share
```

New team members run `engram_team_sync` to absorb all shared knowledge.

### Session Summary

Batch-capture session knowledge before context resets:

```
engram_session_summary(items=[
  {"content": "Fixed auth bug: token refresh was using stale cache", "category": "bugfix"},
  {"content": "User prefers bun over npm", "category": "preference"}
])
```

## CLI

```bash
engram stats                                    # Memory statistics
engram list --domain debugging --limit 10       # List memories by domain
engram search "database" --context "debugging"  # Context-aware search
engram index /path/to/project                   # Index a codebase
engram forget mem_0042                          # Remove a memory
```

All commands support `--json` for machine-readable output.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ENGRAM_DATA_PATH` | `~/.engram/memory` | Where memories are stored on disk |
| `ENGRAM_PROJECT_PATH` | auto-detected from `.git` | Current project root |
| `ENGRAM_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model name |

## How It Works

Engram uses **context-conditioned re-embedding**. When you search for "migration" in a debugging context, the engine doesn't just embed `"migration"` -- it embeds `"In the context of debugging, errors, and failures: migration"`. This shifts the query's position in vector space to land closer to debugging-related memories.

Each memory is embedded in multiple domain layers simultaneously. A single fact like "the auth service throws 401 errors" exists in debugging space, architecture space, and security space -- with different semantic positions in each.

Domains are organized hierarchically (e.g., devops > ci_cd, architecture > backend). Querying a parent domain includes its children.

## Python API

```python
from worldmodel.memory_engine import MemoryEngine

engine = MemoryEngine()
engine.define_domain("work", "professional projects and colleagues")
engine.define_domain("personal", "personal life, hobbies, family")

# Store
engine.ingest("John leads the backend team", source="conversation")
engine.ingest("John loves hiking on weekends", source="conversation")

# Recall (context-dependent)
results = engine.recall("Tell me about John", context="sprint planning")
# -> backend team lead

results = engine.recall("Tell me about John", context="weekend activities")
# -> hiking enthusiast

# Lifecycle
engine.consolidate()  # Decay unused memories, strengthen active ones
engine.forget("mem_0001")  # Explicit removal
insights = engine.reflect()  # Cross-domain connections and gaps

# Persistence
engine.save("./my_memory")
loaded = MemoryEngine.load("./my_memory")
```

## SWE Domain Pack

Pre-built domains optimized for software engineering workflows:

```python
from engram.domains.software_engineering import create_swe_engine

engine = create_swe_engine()
# 14 domains: codebase, architecture, debugging, testing, devops,
#   version_control, performance, security, frontend, backend,
#   data, ci_cd, infrastructure, observability
# 22 seed concepts for immediate recall relevance
```

The `--swe` flag on the MCP server enables this automatically.

## Project Structure

```
worldmodel/          Core engine (context-conditioned re-embedding)
engram/              Product layer
  mcp_server.py      MCP server (12 tools, stdio)
  cli.py             CLI (list, search, stats, index, forget)
  server.py          FastAPI REST API
  project_registry.py  Cross-project memory management
  indexer.py         Codebase indexing (AST, key files, deps)
  team.py            Git-backed team memory
  integrations/      OpenAI, Claude, LangChain adapters
  domains/           Pre-built domain packs
```

## License

Apache 2.0
