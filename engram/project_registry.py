"""Project registry for cross-project memory.

Manages per-project memory stores under ~/.engram/projects/ so that
memories from one project can be recalled from another.

Each project is identified by a deterministic hash of its absolute path,
making it safe to move the registry across machines or rename projects.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class ProjectInfo:
    """Metadata for a registered project."""

    project_id: str  # deterministic hash from project_path
    project_name: str  # human-readable name (e.g. "engram")
    project_path: str  # absolute path to the project root
    data_path: str  # path to this project's memory store
    last_accessed: float  # unix timestamp


class ProjectRegistry:
    """Manages per-project memory stores under ~/.engram/projects/."""

    def __init__(self, root: str = "~/.engram") -> None:
        self._root = Path(root).expanduser()
        self._projects_dir = self._root / "projects"
        self._registry_file = self._root / "registry.json"
        self._projects: dict[str, ProjectInfo] = {}
        self._load_registry()

    @staticmethod
    def project_id_from_path(project_path: str) -> str:
        """Deterministic project ID from absolute path."""
        normalized = str(Path(project_path).resolve()).lower().replace("\\", "/")
        return hashlib.sha256(normalized.encode()).hexdigest()[:12]

    def register_project(
        self,
        project_path: str,
        project_name: str | None = None,
    ) -> ProjectInfo:
        """Register a project.  Creates its memory directory if needed."""
        pid = self.project_id_from_path(project_path)
        if project_name is None:
            project_name = Path(project_path).name

        data_path = str(self._projects_dir / pid)
        info = ProjectInfo(
            project_id=pid,
            project_name=project_name,
            project_path=str(Path(project_path).resolve()),
            data_path=data_path,
            last_accessed=time.time(),
        )
        self._projects[pid] = info
        self._save_registry()
        return info

    def get_all_projects(self) -> list[ProjectInfo]:
        """Return all registered projects."""
        return list(self._projects.values())

    def get_project(self, project_path: str) -> ProjectInfo | None:
        """Look up a project by its path."""
        pid = self.project_id_from_path(project_path)
        return self._projects.get(pid)

    def _load_registry(self) -> None:
        if not self._registry_file.exists():
            return
        try:
            data = json.loads(self._registry_file.read_text(encoding="utf-8"))
            for pid, info_data in data.get("projects", {}).items():
                self._projects[pid] = ProjectInfo(**info_data)
        except (json.JSONDecodeError, TypeError, KeyError):
            pass  # corrupt registry -- start fresh

    def _save_registry(self) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 1,
            "projects": {pid: asdict(info) for pid, info in self._projects.items()},
        }
        self._registry_file.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
