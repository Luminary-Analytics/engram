"""LangChain memory backend integration for Engram.

Provides a LangChain-compatible memory class that uses Engram's
context-dependent recall under the hood.  Drop it into any LangChain
chain or agent as a replacement for ConversationBufferMemory,
ConversationSummaryMemory, etc.

Usage:
    from langchain.chains import ConversationChain
    from langchain_openai import ChatOpenAI
    from engram.integrations.langchain_memory import EngramMemory

    engine = MemoryEngine()
    engine.define_domain("work", "professional work, projects, colleagues")
    engine.define_domain("personal", "personal life, family, hobbies")

    memory = EngramMemory(engine=engine, context_key="context")

    chain = ConversationChain(
        llm=ChatOpenAI(),
        memory=memory,
    )
    chain.invoke({"input": "Tell me about John", "context": "work meeting"})
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from worldmodel.memory_engine import MemoryEngine

try:
    from langchain_core.memory import BaseMemory
except ImportError:
    # Provide a stub so the module can be imported even without
    # langchain installed -- users get a clear error at instantiation.
    class BaseMemory:  # type: ignore[no-redef]
        """Stub: install langchain-core to use EngramMemory."""
        pass


class EngramMemory(BaseMemory):
    """LangChain memory backend powered by Engram's contextual recall.

    Unlike LangChain's built-in memory classes which store flat
    conversation history, EngramMemory provides context-dependent
    retrieval: the same query returns different memories depending
    on the current conversational context.

    Args:
        engine: A configured MemoryEngine instance.
        memory_key: The key used to pass memories into the prompt
            template (default: "history").
        input_key: The key for user input in the chain's inputs
            (default: "input").
        context_key: Optional key for conversational context in the
            chain's inputs.  If provided, the value is used for
            domain-aware recall.  If not provided, recall is global.
        top_k: Number of memories to retrieve per query.
        auto_ingest: If True (default), automatically ingest each
            user input as a new memory.
        return_format: How to format recalled memories:
            "text" (default) -- newline-separated strings
            "list" -- list of dicts with content/relevance/domain
    """

    # Declare fields for Pydantic v2 compat (LangChain BaseMemory
    # uses Pydantic under the hood)
    engine: Any = None
    memory_key: str = "history"
    input_key: str = "input"
    context_key: str | None = None
    top_k: int = 5
    auto_ingest: bool = True
    return_format: str = "text"

    class Config:
        arbitrary_types_allowed = True

    def __init__(
        self,
        engine: "MemoryEngine",
        memory_key: str = "history",
        input_key: str = "input",
        context_key: str | None = None,
        top_k: int = 5,
        auto_ingest: bool = True,
        return_format: str = "text",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.engine = engine
        self.memory_key = memory_key
        self.input_key = input_key
        self.context_key = context_key
        self.top_k = top_k
        self.auto_ingest = auto_ingest
        self.return_format = return_format

    @property
    def memory_variables(self) -> list[str]:
        """Keys this memory injects into the chain's prompt."""
        return [self.memory_key]

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Retrieve contextually relevant memories for the current input.

        If a context_key is configured and present in inputs, it's used
        for domain-aware recall.  Otherwise the input text itself is
        used as both query and (weak) context signal.
        """
        query = inputs.get(self.input_key, "")
        context = inputs.get(self.context_key) if self.context_key else None

        results = self.engine.recall(
            query=query,
            context=context,
            top_k=self.top_k,
        )

        if self.return_format == "list":
            formatted = [
                {
                    "content": r.memory.content,
                    "relevance": round(r.relevance, 3),
                    "domain": r.active_domain,
                    "strength": round(r.memory.strength, 3),
                }
                for r in results
            ]
        else:
            # Default: newline-separated text
            formatted = "\n".join(
                f"- {r.memory.content}" for r in results
            ) if results else ""

        return {self.memory_key: formatted}

    def save_context(
        self,
        inputs: dict[str, Any],
        outputs: dict[str, str],
    ) -> None:
        """Ingest the user's input into Engram memory.

        Called automatically by LangChain after each chain invocation.
        The AI's response is also stored if non-empty.
        """
        if not self.auto_ingest:
            return

        user_input = inputs.get(self.input_key, "")
        if user_input:
            self.engine.ingest(user_input, source="langchain_user")

        # Also ingest the AI response
        ai_output = outputs.get("output", "") or outputs.get("response", "")
        if ai_output:
            self.engine.ingest(ai_output, source="langchain_ai")

    def clear(self) -> None:
        """Clear is a no-op -- Engram manages memory lifecycle via
        consolidate() and forget().  Call engine.consolidate() to
        decay old memories, or engine.forget(key) to remove specific
        ones.
        """
        pass
