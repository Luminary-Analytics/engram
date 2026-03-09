"""Engram CLI -- inspect and manage your memory store.

Usage:
    engram list [--domain X] [--limit N] [--json]
    engram search <query> [--context X] [--top-k N] [--json]
    engram stats [--json]
    engram index [path] [--max-depth N]
    engram forget <key>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _data_path() -> str:
    """Resolve the engram data directory."""
    return os.environ.get("ENGRAM_DATA_PATH", os.path.expanduser("~/.engram/memory"))


def _load_engine():
    """Load the MemoryEngine from disk, applying SWE domains if fresh."""
    from worldmodel.memory_engine import MemoryEngine

    dp = _data_path()
    manifest = Path(dp) / "manifest.json"

    model = os.environ.get("ENGRAM_MODEL", "all-MiniLM-L6-v2")

    if manifest.exists():
        engine = MemoryEngine.load(dp, model_name=model)
    else:
        engine = MemoryEngine(model_name=model)

    # Apply SWE domains if none loaded
    if not engine._world_model._domains:
        try:
            from engram.domains.software_engineering import apply_swe_domains
            apply_swe_domains(engine)
        except ImportError:
            pass

    return engine


def _save_engine(engine) -> None:
    dp = _data_path()
    Path(dp).mkdir(parents=True, exist_ok=True)
    engine.save(dp)


def cmd_list(args) -> None:
    engine = _load_engine()
    memories = list(engine._memories.values())

    if args.domain:
        memories = [m for m in memories if args.domain in m.domains]

    memories.sort(key=lambda m: m.strength, reverse=True)
    memories = memories[: args.limit]

    if args.json:
        out = [
            {
                "key": m.key,
                "content": m.content,
                "domains": m.domains,
                "strength": round(m.strength, 3),
                "access_count": m.access_count,
                "source": m.source,
            }
            for m in memories
        ]
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    if not memories:
        print("No memories found.")
        return

    print(f"{'KEY':<16} {'STR':>5} {'ACC':>4}  {'DOMAINS':<30} CONTENT")
    print("-" * 90)
    for m in memories:
        domains_str = ", ".join(m.domains[:3])
        content_short = m.content[:50].replace("\n", " ")
        if len(m.content) > 50:
            content_short += "..."
        print(
            f"{m.key:<16} {m.strength:>5.2f} {m.access_count:>4}  "
            f"{domains_str:<30} {content_short}"
        )


def cmd_search(args) -> None:
    engine = _load_engine()
    results = engine.recall(
        args.query,
        context=args.context,
        top_k=args.top_k,
    )

    if args.json:
        out = [
            {
                "key": r.memory.key,
                "content": r.memory.content,
                "relevance": round(r.relevance, 3),
                "domain": r.active_domain,
                "strength": round(r.memory.strength, 3),
            }
            for r in results
        ]
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    if not results:
        print("No relevant memories found.")
        return

    for i, r in enumerate(results, 1):
        domain_tag = f" [{r.active_domain}]" if r.active_domain else ""
        print(f"{i}. [{r.memory.key}] (relevance={r.relevance:.2f}){domain_tag}")
        print(f"   {r.memory.content}")
        print()


def cmd_stats(args) -> None:
    engine = _load_engine()
    s = engine.stats()

    if args.json:
        print(json.dumps(s, indent=2, ensure_ascii=False))
        return

    print(f"Total memories: {s['total_memories']}")
    print(f"Avg strength:   {s['avg_strength']:.3f}")
    if s.get("strongest"):
        print(f"Strongest:      {s['strongest']}")
    if s.get("weakest"):
        print(f"Weakest:        {s['weakest']}")
    if s.get("domains"):
        print("\nDomains:")
        for d, count in sorted(s["domains"].items(), key=lambda x: -x[1]):
            print(f"  {d:<30} {count:>4} memories")


def cmd_index(args) -> None:
    from engram.indexer import CodebaseIndexer

    engine = _load_engine()
    indexer = CodebaseIndexer(engine)

    project_path = args.path or os.getcwd()
    print(f"Indexing {project_path} ...")

    result = indexer.index(project_path, max_depth=args.max_depth)

    _save_engine(engine)

    print(f"Done: {result.files_scanned} files scanned, "
          f"{result.memories_created} memories created")
    if result.languages_detected:
        print(f"Languages: {', '.join(result.languages_detected)}")
    if result.key_files_found:
        print(f"Key files: {', '.join(result.key_files_found)}")


def cmd_forget(args) -> None:
    engine = _load_engine()
    if engine.forget(args.key):
        _save_engine(engine)
        print(f"Forgot: {args.key}")
    else:
        print(f"Memory not found: {args.key}")
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="engram",
        description="Engram -- contextual memory for AI agents",
    )
    sub = parser.add_subparsers(dest="command")

    # list
    p_list = sub.add_parser("list", help="List all memories")
    p_list.add_argument("--domain", help="Filter by domain")
    p_list.add_argument("--limit", type=int, default=50)
    p_list.add_argument("--json", action="store_true")

    # search
    p_search = sub.add_parser("search", help="Search memories")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--context", help="Conversational context")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--json", action="store_true")

    # stats
    p_stats = sub.add_parser("stats", help="Memory statistics")
    p_stats.add_argument("--json", action="store_true")

    # index
    p_index = sub.add_parser("index", help="Index a codebase")
    p_index.add_argument("path", nargs="?", help="Project path (default: cwd)")
    p_index.add_argument("--max-depth", type=int, default=4)

    # forget
    p_forget = sub.add_parser("forget", help="Remove a memory by key")
    p_forget.add_argument("key", help="Memory key to forget")

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    handlers = {
        "list": cmd_list,
        "search": cmd_search,
        "stats": cmd_stats,
        "index": cmd_index,
        "forget": cmd_forget,
    }
    handlers[args.command](args)


if __name__ == "__main__":
    main()
