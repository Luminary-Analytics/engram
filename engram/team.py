"""Git-backed team memory for Engram.

Stores shared memories in .engram/team_memory.json in the repo root.
Each developer's Engram reads this file and merges team knowledge
into their local memory engine.  The JSON file is designed to be
committed to git so the whole team shares context.

Usage:
    from engram.team import TeamMemory
    tm = TeamMemory("/path/to/repo")
    tm.share("We chose Postgres for ACID compliance", category="decision")
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from worldmodel.memory_engine import MemoryEngine


@dataclass
class TeamMemoryEntry:
    """A single team memory entry."""

    key: str
    content: str
    author: str  # git user name
    author_email: str  # git user email
    created_at: float
    category: str  # decision, architecture, convention, rationale, onboarding
    tags: dict[str, Any]


class TeamMemory:
    """Manages shared team memory backed by a git-tracked JSON file."""

    FILENAME = ".engram/team_memory.json"

    def __init__(self, repo_root: str) -> None:
        self._root = Path(repo_root).resolve()
        self._file = self._root / self.FILENAME
        self._entries: dict[str, TeamMemoryEntry] = {}
        self._load()

    def _get_git_user(self) -> tuple[str, str]:
        """Get current git user name and email."""
        try:
            name = subprocess.check_output(
                ["git", "config", "user.name"],
                cwd=str(self._root),
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            email = subprocess.check_output(
                ["git", "config", "user.email"],
                cwd=str(self._root),
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            return name, email
        except (subprocess.CalledProcessError, FileNotFoundError):
            return "unknown", "unknown"

    def share(
        self,
        content: str,
        category: str = "decision",
        key: str | None = None,
        tags: dict[str, Any] | None = None,
    ) -> TeamMemoryEntry:
        """Share a memory with the team.

        The memory is written to .engram/team_memory.json which should
        be committed to the repo.

        Args:
            content: The information to share.
            category: Type of knowledge (decision, architecture, etc.)
            key: Optional explicit key.
            tags: Arbitrary metadata.

        Returns:
            The created TeamMemoryEntry.
        """
        author, email = self._get_git_user()

        if key is None:
            key = f"team_{int(time.time())}_{len(self._entries)}"

        entry = TeamMemoryEntry(
            key=key,
            content=content,
            author=author,
            author_email=email,
            created_at=time.time(),
            category=category,
            tags=tags or {},
        )
        self._entries[key] = entry
        self._save()
        return entry

    def get_all(self) -> list[TeamMemoryEntry]:
        """Return all team memories."""
        return list(self._entries.values())

    def merge_into_engine(self, engine: MemoryEngine) -> int:
        """Merge team memories into a MemoryEngine.

        Skips entries that are already present with identical content.

        Args:
            engine: The MemoryEngine to merge into.

        Returns:
            Number of new memories merged.
        """
        merged = 0
        for entry in self._entries.values():
            team_key = f"team:{entry.key}"

            # Skip if already present with same content
            existing = engine._memories.get(team_key)
            if existing and existing.content == entry.content:
                continue

            engine.ingest(
                content=entry.content,
                source=f"team:{entry.author}",
                key=team_key,
                tags={
                    "team_memory": True,
                    "author": entry.author,
                    "category": entry.category,
                    **entry.tags,
                },
            )
            merged += 1
        return merged

    def _load(self) -> None:
        if not self._file.exists():
            return
        try:
            data = json.loads(self._file.read_text(encoding="utf-8"))
            for key, entry_data in data.get("entries", {}).items():
                self._entries[key] = TeamMemoryEntry(**entry_data)
        except (json.JSONDecodeError, TypeError, KeyError):
            pass  # corrupt file -- start fresh

    def _save(self) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 1,
            "entries": {k: asdict(v) for k, v in self._entries.items()},
        }
        self._file.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
