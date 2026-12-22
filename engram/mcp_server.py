"""Engram MCP Server.

A Model Context Protocol server that gives any MCP-compatible AI agent
(Claude Code, Cursor, Windsurf, etc.) persistent, context-aware memory.

The same query returns different memories depending on the current
conversational context -- just like human memory.

Setup (Claude Code):
    python -m pip install "pyengram[mcp]" "mcp>=1.26,<2"
    claude mcp add engram -e ENGRAM_DATA_PATH=~/.engram/memory -- python -m engram.mcp_server --swe

    That's it. The project root is auto-detected from .git.

Environment variables (all optional):
    ENGRAM_DATA_PATH     -- where to persist memory (default: in-memory only)
    ENGRAM_PROJECT_PATH  -- override project root (auto-detected from .git if not set)
    ENGRAM_MODEL         -- embedding model name (default: all-MiniLM-L6-v2)
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from worldmodel.memory_engine import MemoryEngine

# ── Engine lifecycle ─────────────────────────────────────────────

_engine: MemoryEngine | None = None


def _detect_project_path() -> str | None:
    """Auto-detect the project root by walking up from cwd to find .git."""
    project_path = os.environ.get("ENGRAM_PROJECT_PATH")
    if project_path:
        return str(Path(project_path).expanduser().resolve())

    # Walk up from cwd looking for .git
    current = Path.cwd().resolve()
    for parent in [current, *current.parents]:
        if (parent / ".git").exists():
            return str(parent)

    return None


def _get_engine() -> MemoryEngine:
    global _engine
    if _engine is not None:
        return _engine

    model_name = os.environ.get("ENGRAM_MODEL", "all-MiniLM-L6-v2")
    data_path = os.environ.get("ENGRAM_DATA_PATH")
    if data_path:
        data_path = str(Path(data_path).expanduser())

    # Load from disk if data exists
    if data_path and os.path.exists(os.path.join(data_path, "manifest.json")):
        _engine = MemoryEngine.load(data_path, model_name=model_name)
    else:
        _engine = MemoryEngine(model_name=model_name)

    # Apply SWE domain pack if requested
    if "--swe" in sys.argv:
        from engram.domains.software_engineering import apply_swe_domains
        # Only apply if domains aren't already loaded (from disk)
        if not _engine._world_model._domains:
            apply_swe_domains(_engine)

    # Register project (auto-detected or from env var)
    project_path = _detect_project_path()
    if project_path:
        try:
            from engram.project_registry import ProjectRegistry
            registry = ProjectRegistry()
            registry.register_project(project_path)
        except Exception:
            pass  # non-critical

    return _engine


def _save_engine() -> None:
    """Persist engine to disk if ENGRAM_DATA_PATH is set."""
    data_path = os.environ.get("ENGRAM_DATA_PATH")
    if data_path and _engine is not None:
        data_path = str(Path(data_path).expanduser())
        os.makedirs(data_path, exist_ok=True)
        _engine.save(data_path)


# ── MCP Server ───────────────────────────────────────────────────

INSTRUCTIONS = """\
You have access to Engram, a persistent memory system that remembers \
information across sessions. Use it proactively:

WHEN TO REMEMBER (engram_remember):
- User shares project decisions, architecture choices, or preferences
- You discover important codebase patterns, conventions, or gotchas
- A bug is fixed -- remember the root cause and solution
- User corrects you or clarifies something -- remember the correction
- Any fact the user would expect you to "just know" next time

WHEN TO RECALL (engram_recall):
- At the START of each session: recall memories relevant to the current \
project or working directory to orient yourself
- Before making architectural decisions: check if past decisions were recorded
- When debugging: check if similar issues have been seen before
- When the user asks "do you remember" or references past conversations
- Always provide a context parameter describing the current situation \
(e.g. "debugging auth service", "planning new feature", "code review") -- \
this is what makes recall context-aware

WHEN TO SEARCH GLOBALLY (engram_recall_global):
- When you encounter an error or pattern you suspect was seen in another project
- When the user mentions "we did this before" or "in another repo"
- When debugging an issue that seems familiar but has no local memories

WHEN TO INDEX A CODEBASE (engram_index_codebase):
- The FIRST time you work in a project that has no indexed memories
- When the user asks you to "learn" or "understand" the codebase
- After major structural changes (new modules, large refactors)

WHEN TO SHARE WITH THE TEAM (engram_share):
- When an architectural decision is made (ask the user first)
- When a convention or coding standard is established
- When the rationale for a technology choice is discussed
- When onboarding information is relevant

WHEN TO REFLECT (engram_reflect):
- When the user asks for a summary of what you know
- Periodically, to surface connections across different areas

WHEN TO FORGET (engram_forget):
- When the user says information is outdated or wrong
- When a remembered fact has been superseded

AT THE END OF EACH SESSION (engram_session_summary):
- Before you finish, call engram_session_summary with a list of everything \
noteworthy: decisions made, bugs fixed, patterns discovered, user preferences, \
architectural choices, and gotchas
- Each item should be a standalone fact useful in future sessions
- Include a session_context describing what the session was about
- This is the most important call -- it preserves institutional knowledge \
even when you forget to remember individual items during the conversation

AT SESSION START:
- Call engram_team_sync to pick up any new team knowledge
- Call engram_recall with the current project/task context

Be proactive. Don't wait for the user to ask you to remember -- if \
something seems worth retaining for future sessions, store it.\
"""


@asynccontextmanager
async def engram_lifespan(server_instance: Server) -> AsyncIterator[dict]:
    """MCP lifespan hook: consolidate + save on shutdown."""
    yield {}
    # Shutdown: consolidate and persist
    if _engine is not None:
        _engine.consolidate()
        _save_engine()


server = Server("engram", instructions=INSTRUCTIONS)


# ── Tools ────────────────────────────────────────────────────────

@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        # ── Original 6 tools ──────────────────────────────────
        Tool(
            name="engram_remember",
            description=(
                "Store information in long-term memory. Use this when the "
                "user shares a fact, preference, project detail, or anything "
                "worth remembering across sessions. Memories are automatically "
                "categorized into relevant domains."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The information to remember",
                    },
                    "source": {
                        "type": "string",
                        "description": (
                            "Where this info came from "
                            "(e.g. 'user', 'code_review', 'debugging')"
                        ),
                        "default": "conversation",
                    },
                },
                "required": ["content"],
            },
        ),
        Tool(
            name="engram_recall",
            description=(
                "Retrieve relevant memories based on a query. The context "
                "parameter is key: it describes the current situation so "
                "memories are filtered by relevance to that context. "
                "For example, querying 'auth' in a 'debugging' context "
                "returns error-related memories, while 'auth' in an "
                "'architecture' context returns design decisions."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search memory for",
                    },
                    "context": {
                        "type": "string",
                        "description": (
                            "Current conversational context that shapes "
                            "which memories are relevant (e.g. 'debugging "
                            "a production issue', 'planning new feature', "
                            "'code review')"
                        ),
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of memories to retrieve (default: 5)",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="engram_forget",
            description=(
                "Remove a specific memory by its key. Use this when the "
                "user asks to forget something or when information is "
                "outdated and should be removed."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "The memory key to forget",
                    },
                },
                "required": ["key"],
            },
        ),
        Tool(
            name="engram_reflect",
            description=(
                "Analyze memory to find cross-domain connections, knowledge "
                "gaps, and patterns. Use this to surface insights about what "
                "you know, what's missing, and how different areas connect."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="engram_define_domain",
            description=(
                "Define a new knowledge domain for organizing memories. "
                "Domains represent distinct contexts where the same "
                "information might have different relevance. For example, "
                "'frontend' and 'backend' are different domains where "
                "'performance' means different things."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Short domain name (e.g. 'frontend', 'devops')",
                    },
                    "description": {
                        "type": "string",
                        "description": (
                            "What this domain covers. Be descriptive -- this "
                            "text is used for semantic matching."
                        ),
                    },
                    "parent": {
                        "type": "string",
                        "description": "Parent domain name for hierarchical organization (optional)",
                    },
                },
                "required": ["name", "description"],
            },
        ),
        Tool(
            name="engram_stats",
            description=(
                "Get statistics about the current memory store: total "
                "memories, memories per domain, average strength, and "
                "strongest/weakest memories."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),

        # ── Feature 1: Auto-Capture ──────────────────────────
        Tool(
            name="engram_session_summary",
            description=(
                "Batch-store a session summary. Call this at the END of "
                "each session with a list of key decisions, bug fixes, "
                "discoveries, and patterns from the conversation. Each "
                "item should have a content string and a category. This "
                "is more efficient than individual engram_remember calls "
                "and ensures nothing is lost."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "content": {
                                    "type": "string",
                                    "description": "What to remember",
                                },
                                "category": {
                                    "type": "string",
                                    "enum": [
                                        "decision", "bugfix", "pattern",
                                        "preference", "architecture",
                                        "gotcha", "other",
                                    ],
                                    "description": "Type of knowledge",
                                },
                            },
                            "required": ["content", "category"],
                        },
                        "description": "List of items to store from this session",
                    },
                    "session_context": {
                        "type": "string",
                        "description": "Brief description of what this session was about",
                    },
                },
                "required": ["items"],
            },
        ),

        # ── Feature 2: Cross-Project Recall ───────────────────
        Tool(
            name="engram_recall_global",
            description=(
                "Search across ALL projects for relevant memories. Use "
                "this when you suspect a similar problem was solved in "
                "another project, or when looking for cross-project "
                "patterns. Results include the source project name."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for across all projects",
                    },
                    "context": {
                        "type": "string",
                        "description": "Current context for domain-aware search",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results (default: 5)",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        ),

        # ── Feature 3: Larger Embedding Model ─────────────────
        Tool(
            name="engram_reembed",
            description=(
                "Re-embed all memories using the current model. Use this "
                "after upgrading to a larger embedding model (via ENGRAM_MODEL "
                "env var) to update all existing memories. One-time operation."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),

        # ── Feature 4: Codebase Indexing ──────────────────────
        Tool(
            name="engram_index_codebase",
            description=(
                "Index a codebase to build structural memory. Scans file "
                "structure, key config files (README, pyproject.toml, "
                "package.json, Dockerfile), and source files to extract "
                "classes, functions, and imports. Call this when first "
                "entering a new project or when the user asks to 'learn' "
                "the codebase. Results are stored as memories recalled "
                "automatically in future sessions."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "project_path": {
                        "type": "string",
                        "description": (
                            "Absolute path to the project root. "
                            "Defaults to ENGRAM_PROJECT_PATH."
                        ),
                    },
                    "max_depth": {
                        "type": "integer",
                        "description": "Maximum directory depth to scan (default: 4)",
                        "default": 4,
                    },
                },
            },
        ),

        # ── Feature 5: Team Memory ────────────────────────────
        Tool(
            name="engram_share",
            description=(
                "Share a memory with the team. Stores information in a "
                "git-tracked file (.engram/team_memory.json) that all "
                "developers can access. Use for architectural decisions, "
                "conventions, rationale for tech choices, and onboarding."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "What to share with the team",
                    },
                    "category": {
                        "type": "string",
                        "enum": [
                            "decision", "architecture", "convention",
                            "rationale", "onboarding", "other",
                        ],
                        "description": "Type of team knowledge",
                        "default": "decision",
                    },
                },
                "required": ["content"],
            },
        ),
        Tool(
            name="engram_team_sync",
            description=(
                "Sync team memories from the shared .engram/team_memory.json "
                "file into your local memory. Call this at session start to "
                "pick up knowledge shared by teammates."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
    ]


# ── Tool handlers ────────────────────────────────────────────────

@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    engine = _get_engine()

    # ── Original tools ────────────────────────────────────────

    if name == "engram_remember":
        mem = engine.ingest(
            content=arguments["content"],
            source=arguments.get("source", "conversation"),
        )
        _save_engine()
        result = {
            "status": "remembered",
            "key": mem.key,
            "content": mem.content,
            "domains": mem.domains,
        }

    elif name == "engram_recall":
        results = engine.recall(
            query=arguments["query"],
            context=arguments.get("context"),
            top_k=arguments.get("top_k", 5),
        )
        _save_engine()  # recall updates access counts
        result = {
            "memories": [
                {
                    "key": r.memory.key,
                    "content": r.memory.content,
                    "relevance": round(r.relevance, 3),
                    "domain": r.active_domain,
                    "strength": round(r.memory.strength, 3),
                    "access_count": r.memory.access_count,
                }
                for r in results
            ],
            "count": len(results),
            "context_domain": results[0].active_domain if results else None,
        }

    elif name == "engram_forget":
        key = arguments["key"]
        forgotten = engine.forget(key)
        if forgotten:
            _save_engine()
        result = {
            "status": "forgotten" if forgotten else "not_found",
            "key": key,
        }

    elif name == "engram_reflect":
        insights = engine.reflect()
        result = {
            "insights": [
                {
                    "type": i.type,
                    "description": i.description,
                    "confidence": round(i.confidence, 3),
                    "domains": i.domains,
                }
                for i in insights[:10]
            ],
            "total_insights": len(insights),
        }

    elif name == "engram_define_domain":
        try:
            engine.define_domain(
                arguments["name"],
                arguments["description"],
                parent=arguments.get("parent"),
            )
            _save_engine()
            result = {"status": "created", "domain": arguments["name"]}
        except KeyError as e:
            result = {"status": "error", "message": str(e)}

    elif name == "engram_stats":
        result = engine.stats()

    # ── Feature 1: Auto-Capture ───────────────────────────────

    elif name == "engram_session_summary":
        items = arguments["items"]
        session_ctx = arguments.get("session_context", "conversation")
        stored = []
        for item in items:
            mem = engine.ingest(
                content=item["content"],
                source=f"session_summary:{item.get('category', 'other')}",
                tags={
                    "category": item.get("category", "other"),
                    "session_context": session_ctx,
                    "auto_captured": True,
                },
            )
            stored.append({
                "key": mem.key,
                "content": mem.content,
                "domains": mem.domains,
            })
        _save_engine()
        result = {
            "status": "stored",
            "count": len(stored),
            "items": stored,
        }

    # ── Feature 2: Cross-Project Recall ───────────────────────

    elif name == "engram_recall_global":
        result = _handle_recall_global(engine, arguments)

    # ── Feature 3: Larger Embedding Model ─────────────────────

    elif name == "engram_reembed":
        summary = engine.reembed_all()
        _save_engine()
        result = {"status": "reembedded", **summary}

    # ── Feature 4: Codebase Indexing ──────────────────────────

    elif name == "engram_index_codebase":
        result = _handle_index_codebase(engine, arguments)

    # ── Feature 5: Team Memory ────────────────────────────────

    elif name == "engram_share":
        result = _handle_share(engine, arguments)

    elif name == "engram_team_sync":
        result = _handle_team_sync(engine)

    else:
        result = {"error": f"Unknown tool: {name}"}

    return [TextContent(type="text", text=json.dumps(result, indent=2))]


# ── Feature handler helpers ──────────────────────────────────────

def _handle_recall_global(engine: MemoryEngine, arguments: dict) -> dict:
    """Search across all registered projects."""
    try:
        from engram.project_registry import ProjectRegistry
    except ImportError:
        return {"error": "project_registry module not available"}

    registry = ProjectRegistry()
    projects = registry.get_all_projects()

    if not projects:
        return {
            "memories": [],
            "count": 0,
            "message": "No projects registered. Set ENGRAM_PROJECT_PATH to enable cross-project recall.",
        }

    # Load engines for all projects (with caching)
    engines: list[tuple[str, MemoryEngine]] = []
    current_data_path = os.environ.get("ENGRAM_DATA_PATH", "")
    if current_data_path:
        current_data_path = str(Path(current_data_path).expanduser().resolve())

    for proj in projects:
        proj_data = proj.data_path
        # Skip the current project (already in `engine`)
        if proj_data and str(Path(proj_data).resolve()) == current_data_path:
            engines.append((proj.project_name, engine))
            continue
        # Load other projects
        if os.path.exists(os.path.join(proj_data, "manifest.json")):
            try:
                model_name = os.environ.get("ENGRAM_MODEL", "all-MiniLM-L6-v2")
                other_engine = MemoryEngine.load(proj_data, model_name=model_name)
                engines.append((proj.project_name, other_engine))
            except Exception:
                continue

    if not engines:
        # At minimum, include the current engine
        engines.append(("current", engine))

    results = MemoryEngine.recall_across(
        engines,
        query=arguments["query"],
        context=arguments.get("context"),
        top_k=arguments.get("top_k", 5),
    )

    return {
        "memories": [
            {
                "key": r.memory.key,
                "content": r.memory.content,
                "relevance": round(r.relevance, 3),
                "domain": r.active_domain,
                "source_project": r.memory.tags.get("_source_project", "unknown"),
                "explanation": r.explanation,
            }
            for r in results
        ],
        "count": len(results),
        "projects_searched": len(engines),
    }


def _handle_index_codebase(engine: MemoryEngine, arguments: dict) -> dict:
    """Index a codebase into memory."""
    project_path = arguments.get("project_path") or _detect_project_path()
    if not project_path:
        return {"error": "No project_path provided and ENGRAM_PROJECT_PATH not set"}

    project_path = str(Path(project_path).expanduser().resolve())
    if not os.path.isdir(project_path):
        return {"error": f"Directory not found: {project_path}"}

    try:
        from engram.indexer import CodebaseIndexer
    except ImportError:
        return {"error": "indexer module not available"}

    indexer = CodebaseIndexer(engine)
    idx_result = indexer.index(
        project_path,
        max_depth=arguments.get("max_depth", 4),
    )
    _save_engine()

    return {
        "status": "indexed",
        "files_scanned": idx_result.files_scanned,
        "memories_created": idx_result.memories_created,
        "languages": idx_result.languages_detected,
        "key_files": idx_result.key_files_found,
    }


def _handle_share(engine: MemoryEngine, arguments: dict) -> dict:
    """Share a memory with the team."""
    project_path = _detect_project_path()
    if not project_path:
        return {"error": "ENGRAM_PROJECT_PATH not set -- cannot determine repo root"}

    try:
        from engram.team import TeamMemory
    except ImportError:
        return {"error": "team module not available"}

    tm = TeamMemory(project_path)
    entry = tm.share(
        content=arguments["content"],
        category=arguments.get("category", "decision"),
    )

    # Also store locally
    engine.ingest(
        content=arguments["content"],
        source=f"team:{entry.author}",
        key=f"team:{entry.key}",
        tags={
            "team_memory": True,
            "author": entry.author,
            "category": entry.category,
        },
    )
    _save_engine()

    return {
        "status": "shared",
        "key": entry.key,
        "author": entry.author,
        "file": str(Path(project_path) / TeamMemory.FILENAME),
    }


def _handle_team_sync(engine: MemoryEngine) -> dict:
    """Sync team memories into local engine."""
    project_path = _detect_project_path()
    if not project_path:
        return {"error": "ENGRAM_PROJECT_PATH not set"}

    try:
        from engram.team import TeamMemory
    except ImportError:
        return {"error": "team module not available"}

    tm = TeamMemory(project_path)
    merged = tm.merge_into_engine(engine)
    if merged > 0:
        _save_engine()

    return {
        "status": "synced",
        "new_memories": merged,
        "total_team": len(tm.get_all()),
    }


# ── Entry point ──────────────────────────────────────────────────

async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
