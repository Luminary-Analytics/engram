"""Anthropic Claude tool use integration for Engram.

Provides tool definitions and a handler that lets any Claude-powered
agent use Engram as its memory system via tool use.

Usage:
    import anthropic
    from engram.integrations.claude_tools import engram_tools, handle_tool_use

    engine = MemoryEngine()
    # ... define domains, ingest memories ...

    client = anthropic.Anthropic()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=messages,
        tools=engram_tools(),
    )

    # When Claude uses a tool:
    for block in response.content:
        if block.type == "tool_use":
            result = handle_tool_use(engine, block)
"""

from __future__ import annotations

import json
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from worldmodel.memory_engine import MemoryEngine


def engram_tools() -> list[dict]:
    """Return Anthropic-format tool definitions for Engram operations.

    These can be passed directly to the `tools` parameter of
    client.messages.create().
    """
    return [
        {
            "name": "engram_remember",
            "description": (
                "Store a piece of information in long-term memory. "
                "Use this when the user shares a fact, preference, or "
                "detail worth remembering for future conversations."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The information to remember",
                    },
                    "source": {
                        "type": "string",
                        "description": "Where this info came from",
                        "default": "conversation",
                    },
                },
                "required": ["content"],
            },
        },
        {
            "name": "engram_recall",
            "description": (
                "Retrieve relevant memories based on the current topic. "
                "The context parameter should describe the current "
                "conversational situation to get contextually relevant results."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search memory for",
                    },
                    "context": {
                        "type": "string",
                        "description": "Current conversational context",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of memories to retrieve",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
        {
            "name": "engram_reflect",
            "description": (
                "Analyze memory to find connections, patterns, and "
                "knowledge gaps across different life domains."
            ),
            "input_schema": {
                "type": "object",
                "properties": {},
            },
        },
    ]


def handle_tool_use(
    engine: MemoryEngine,
    tool_use_block: Any,
) -> dict:
    """Handle a Claude tool use block by routing it to the MemoryEngine.

    Args:
        engine: The MemoryEngine instance.
        tool_use_block: A tool_use content block from the Claude response.

    Returns:
        Dict suitable for use as tool_result content.
    """
    name = tool_use_block.name
    args = tool_use_block.input

    if name == "engram_remember":
        mem = engine.ingest(
            content=args["content"],
            source=args.get("source", "conversation"),
        )
        return {
            "status": "remembered",
            "key": mem.key,
            "domains": mem.domains,
        }

    elif name == "engram_recall":
        results = engine.recall(
            query=args["query"],
            context=args.get("context"),
            top_k=args.get("top_k", 5),
        )
        return {
            "memories": [
                {
                    "content": r.memory.content,
                    "relevance": round(r.relevance, 3),
                    "domain": r.active_domain,
                }
                for r in results
            ]
        }

    elif name == "engram_reflect":
        insights = engine.reflect()
        return {
            "insights": [
                {
                    "type": i.type,
                    "description": i.description,
                    "confidence": round(i.confidence, 3),
                }
                for i in insights[:5]
            ]
        }

    else:
        return {"error": f"Unknown tool: {name}"}
