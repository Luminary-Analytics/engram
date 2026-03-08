"""OpenAI function calling integration for Engram.

Provides tool definitions and a handler that lets any OpenAI-powered
agent use Engram as its memory system via function calling.

Usage:
    from openai import OpenAI
    from engram.integrations.openai_tools import engram_tools, handle_tool_call

    engine = MemoryEngine()
    # ... define domains, ingest memories ...

    client = OpenAI()
    response = client.chat.completions.create(
        model="gpt-4",
        messages=messages,
        tools=engram_tools(),
    )

    # When the model calls a tool:
    for tool_call in response.choices[0].message.tool_calls:
        result = handle_tool_call(engine, tool_call)
"""

from __future__ import annotations

import json
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from worldmodel.memory_engine import MemoryEngine


def engram_tools() -> list[dict]:
    """Return OpenAI-format tool definitions for Engram operations.

    These can be passed directly to the `tools` parameter of
    chat.completions.create().
    """
    return [
        {
            "type": "function",
            "function": {
                "name": "engram_remember",
                "description": (
                    "Store a piece of information in long-term memory. "
                    "Use this when the user shares a fact, preference, or "
                    "detail worth remembering for future conversations."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": "The information to remember",
                        },
                        "source": {
                            "type": "string",
                            "description": "Where this info came from (e.g. 'user_told_me', 'observation')",
                            "default": "conversation",
                        },
                    },
                    "required": ["content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "engram_recall",
                "description": (
                    "Retrieve relevant memories based on the current topic. "
                    "Use this to recall what you know about a subject. "
                    "The context parameter should describe the current "
                    "conversational situation to get contextually relevant results."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "What to search memory for",
                        },
                        "context": {
                            "type": "string",
                            "description": "Current conversational context (e.g. 'discussing work projects', 'planning weekend')",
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
        },
        {
            "type": "function",
            "function": {
                "name": "engram_reflect",
                "description": (
                    "Analyze memory to find connections, patterns, and "
                    "knowledge gaps. Use this to surface insights about "
                    "what you know about the user."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        },
    ]


def handle_tool_call(
    engine: MemoryEngine,
    tool_call: Any,
) -> str:
    """Handle an OpenAI tool call by routing it to the MemoryEngine.

    Args:
        engine: The MemoryEngine instance.
        tool_call: A tool call object from the OpenAI response.

    Returns:
        JSON string result suitable for including in the messages
        as a tool response.
    """
    name = tool_call.function.name
    args = json.loads(tool_call.function.arguments)

    if name == "engram_remember":
        mem = engine.ingest(
            content=args["content"],
            source=args.get("source", "conversation"),
        )
        return json.dumps({
            "status": "remembered",
            "key": mem.key,
            "domains": mem.domains,
        })

    elif name == "engram_recall":
        results = engine.recall(
            query=args["query"],
            context=args.get("context"),
            top_k=args.get("top_k", 5),
        )
        return json.dumps({
            "memories": [
                {
                    "content": r.memory.content,
                    "relevance": round(r.relevance, 3),
                    "domain": r.active_domain,
                }
                for r in results
            ]
        })

    elif name == "engram_reflect":
        insights = engine.reflect()
        return json.dumps({
            "insights": [
                {
                    "type": i.type,
                    "description": i.description,
                    "confidence": round(i.confidence, 3),
                }
                for i in insights[:5]
            ]
        })

    else:
        return json.dumps({"error": f"Unknown tool: {name}"})
