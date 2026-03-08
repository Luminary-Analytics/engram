"""Engram MCP Server.

A Model Context Protocol server that gives any MCP-compatible AI agent
(Claude Code, Cursor, Windsurf, etc.) persistent, context-aware memory.

The same query returns different memories depending on the current
conversational context -- just like human memory.

Setup (Claude Code):
    Add to ~/.claude/settings.json:
    {
      "mcpServers": {
        "engram": {
          "command": "python",
          "args": ["-m", "engram.mcp_server"],
          "env": {
            "ENGRAM_DATA_PATH": "~/.engram/memory"
          }
        }
      }
    }

    Or with the SWE domain pack pre-loaded:
    {
      "mcpServers": {
        "engram": {
          "command": "python",
          "args": ["-m", "engram.mcp_server", "--swe"],
          "env": {
            "ENGRAM_DATA_PATH": "~/.engram/memory"
          }
        }
      }
    }
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from worldmodel.memory_engine import MemoryEngine

# ── Engine lifecycle ─────────────────────────────────────────────

_engine: MemoryEngine | None = None


def _get_engine() -> MemoryEngine:
    global _engine
    if _engine is not None:
        return _engine

    data_path = os.environ.get("ENGRAM_DATA_PATH")
    if data_path:
        data_path = str(Path(data_path).expanduser())

    # Load from disk if data exists
    if data_path and os.path.exists(os.path.join(data_path, "manifest.json")):
        _engine = MemoryEngine.load(data_path)
    else:
        _engine = MemoryEngine()

    # Apply SWE domain pack if requested
    if "--swe" in sys.argv:
        from engram.domains.software_engineering import apply_swe_domains
        # Only apply if domains aren't already loaded (from disk)
        if not _engine._world_model._domains:
            apply_swe_domains(_engine)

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

WHEN TO REFLECT (engram_reflect):
- When the user asks for a summary of what you know
- Periodically, to surface connections across different areas

WHEN TO FORGET (engram_forget):
- When the user says information is outdated or wrong
- When a remembered fact has been superseded

Be proactive. Don't wait for the user to ask you to remember -- if \
something seems worth retaining for future sessions, store it. The memory \
persists across sessions, so anything you remember now will be available \
in every future conversation.\
"""

server = Server("engram", instructions=INSTRUCTIONS)


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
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
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    engine = _get_engine()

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

    else:
        result = {"error": f"Unknown tool: {name}"}

    return [TextContent(type="text", text=json.dumps(result, indent=2))]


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
