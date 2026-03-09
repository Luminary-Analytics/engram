"""Codebase indexer for Engram.

Walks a project directory, identifies key files, extracts structural
information, and ingests it as memories with appropriate domain tags.

Usage:
    from engram.indexer import CodebaseIndexer
    indexer = CodebaseIndexer(engine)
    result = indexer.index("/path/to/project")
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from worldmodel.memory_engine import MemoryEngine


# Directories to always skip when walking
SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn",
    "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache",
    ".venv", "venv", "env",
    "dist", "build", ".next", ".nuxt",
    ".tox", ".eggs", "*.egg-info",
    ".cache", ".engram",
})

# Files that contain high-value project information
KEY_FILES: dict[str, str] = {
    "README.md": "project overview and documentation",
    "README.rst": "project overview and documentation",
    "ARCHITECTURE.md": "architecture documentation and design rationale",
    "CONTRIBUTING.md": "contribution guidelines and development workflow",
    "CLAUDE.md": "AI agent project instructions",
    "package.json": "Node.js project configuration and dependencies",
    "pyproject.toml": "Python project configuration and dependencies",
    "setup.py": "Python project setup configuration",
    "setup.cfg": "Python project setup configuration",
    "requirements.txt": "Python dependency list",
    "Cargo.toml": "Rust project configuration and dependencies",
    "go.mod": "Go module configuration and dependencies",
    "Makefile": "build targets and automation",
    "Dockerfile": "container build configuration",
    "docker-compose.yml": "container orchestration configuration",
    "docker-compose.yaml": "container orchestration configuration",
    "tsconfig.json": "TypeScript compiler configuration",
    ".env.example": "environment variable template",
}


@dataclass
class IndexResult:
    """Summary of a codebase indexing operation."""

    files_scanned: int = 0
    memories_created: int = 0
    languages_detected: list[str] = field(default_factory=list)
    key_files_found: list[str] = field(default_factory=list)


class CodebaseIndexer:
    """Indexes a codebase into Engram memories."""

    def __init__(self, engine: MemoryEngine) -> None:
        self._engine = engine

    def index(
        self,
        project_path: str,
        max_depth: int = 4,
        max_files: int = 500,
    ) -> IndexResult:
        """Index a codebase at the given path.

        Args:
            project_path: Absolute path to the project root.
            max_depth: Maximum directory depth to walk.
            max_files: Maximum source files to parse.

        Returns:
            IndexResult with summary statistics.
        """
        root = Path(project_path).resolve()
        result = IndexResult()

        # Phase 1: File structure overview
        self._index_file_structure(root, max_depth)
        result.memories_created += 1

        # Phase 2: Key files (README, config, etc.)
        result.key_files_found = self._index_key_files(root)
        result.memories_created += len(result.key_files_found)

        # Phase 3: Language-specific analysis
        languages = self._detect_languages(root)
        result.languages_detected = languages

        if "python" in languages:
            count = self._index_python_files(root, max_files)
            result.files_scanned += count
            result.memories_created += count

        if "javascript" in languages or "typescript" in languages:
            count = self._index_js_structure(root)
            result.memories_created += count

        # Phase 4: Dependencies
        deps_count = self._index_dependencies(root)
        result.memories_created += deps_count

        # Phase 5: CI/CD
        ci_count = self._index_ci_cd(root)
        result.memories_created += ci_count

        return result

    def _index_file_structure(self, root: Path, max_depth: int) -> None:
        """Ingest a high-level directory tree as a memory."""
        tree_lines: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root):
            depth = len(Path(dirpath).relative_to(root).parts)
            if depth > max_depth:
                dirnames.clear()
                continue

            # Filter directories
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in SKIP_DIRS and not d.startswith(".")
            )

            rel = Path(dirpath).relative_to(root)
            indent = "  " * depth
            dirname = rel.name or root.name
            tree_lines.append(f"{indent}{dirname}/")

            for f in sorted(filenames)[:15]:
                if not f.startswith("."):
                    tree_lines.append(f"{indent}  {f}")

        tree_str = "\n".join(tree_lines[:80])
        self._engine.ingest(
            content=f"Project file structure:\n{tree_str}",
            source="codebase_index",
            key="index:file_structure",
            tags={"indexed": True, "type": "file_structure"},
        )

    def _index_key_files(self, root: Path) -> list[str]:
        """Read and summarize key project files."""
        found: list[str] = []

        for filename, description in KEY_FILES.items():
            filepath = root / filename
            if not filepath.exists() or not filepath.is_file():
                continue

            found.append(filename)
            try:
                content = filepath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            # Truncate long files but keep enough for context
            summary = content[:800] if len(content) > 800 else content

            self._engine.ingest(
                content=f"{filename} ({description}): {summary}",
                source="codebase_index",
                key=f"index:keyfile:{filename.replace('/', '_')}",
                tags={"indexed": True, "type": "key_file", "file": filename},
            )

        return found

    def _detect_languages(self, root: Path) -> list[str]:
        """Detect programming languages used in the project."""
        extensions: dict[str, str] = {
            ".py": "python",
            ".js": "javascript",
            ".ts": "typescript",
            ".tsx": "typescript",
            ".jsx": "javascript",
            ".rs": "rust",
            ".go": "go",
            ".java": "java",
            ".rb": "ruby",
            ".cpp": "cpp",
            ".c": "c",
            ".cs": "csharp",
        }

        found: set[str] = set()
        count = 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames
                if d not in SKIP_DIRS and not d.startswith(".")
            ]
            for f in filenames:
                ext = Path(f).suffix.lower()
                if ext in extensions:
                    found.add(extensions[ext])
                count += 1
                if count > 2000:
                    return sorted(found)

        return sorted(found)

    def _index_python_files(self, root: Path, max_files: int) -> int:
        """Extract class/function definitions from Python files via AST."""
        py_files = sorted(root.rglob("*.py"))[:max_files]
        indexed = 0

        for pyfile in py_files:
            rel = pyfile.relative_to(root)

            # Skip hidden dirs, venvs, etc.
            if any(
                part in SKIP_DIRS or part.startswith(".")
                for part in rel.parts
            ):
                continue

            try:
                source = pyfile.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(source)
            except (SyntaxError, UnicodeDecodeError, OSError):
                continue

            classes: list[str] = []
            functions: list[str] = []
            imports: list[str] = []

            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    bases = [_ast_name(b) for b in node.bases]
                    if bases:
                        classes.append(f"{node.name}({', '.join(bases)})")
                    else:
                        classes.append(node.name)
                elif isinstance(node, ast.FunctionDef) and node.col_offset == 0:
                    # Only top-level functions (not methods)
                    functions.append(node.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module)

            if not classes and not functions:
                continue

            parts = [f"File: {rel}"]
            if classes:
                parts.append(f"Classes: {', '.join(classes)}")
            if functions:
                parts.append(f"Functions: {', '.join(functions[:10])}")
            if imports:
                unique_imports = sorted(set(imports))[:8]
                parts.append(f"Key imports: {', '.join(unique_imports)}")

            self._engine.ingest(
                content=". ".join(parts),
                source="codebase_index",
                key=f"index:py:{rel}",
                tags={"indexed": True, "type": "python_module", "file": str(rel)},
            )
            indexed += 1

        return indexed

    def _index_js_structure(self, root: Path) -> int:
        """Extract high-level JS/TS project structure."""
        # Just index the directory structure for JS/TS projects
        # (AST parsing would require a JS parser)
        src_dirs = ["src", "app", "pages", "components", "lib", "utils"]
        indexed = 0

        for dirname in src_dirs:
            dir_path = root / dirname
            if not dir_path.is_dir():
                continue

            files: list[str] = []
            for f in sorted(dir_path.rglob("*")):
                if f.is_file() and f.suffix in (".js", ".ts", ".tsx", ".jsx"):
                    rel = f.relative_to(root)
                    if not any(p in SKIP_DIRS for p in rel.parts):
                        files.append(str(rel))

            if files:
                file_list = ", ".join(files[:20])
                self._engine.ingest(
                    content=f"JavaScript/TypeScript files in {dirname}/: {file_list}",
                    source="codebase_index",
                    key=f"index:js:{dirname}",
                    tags={"indexed": True, "type": "js_structure", "dir": dirname},
                )
                indexed += 1

        return indexed

    def _index_dependencies(self, root: Path) -> int:
        """Extract dependency lists from package manifests."""
        indexed = 0

        # Python: pyproject.toml
        pyproject = root / "pyproject.toml"
        if pyproject.exists():
            try:
                # Python 3.11+
                import tomllib
            except ImportError:
                try:
                    import tomli as tomllib  # type: ignore[no-redef]
                except ImportError:
                    tomllib = None  # type: ignore[assignment]

            if tomllib is not None:
                try:
                    with open(pyproject, "rb") as f:
                        data = tomllib.load(f)
                    deps = data.get("project", {}).get("dependencies", [])
                    if deps:
                        self._engine.ingest(
                            content=f"Python dependencies: {', '.join(deps)}",
                            source="codebase_index",
                            key="index:deps:python",
                            tags={"indexed": True, "type": "dependencies", "lang": "python"},
                        )
                        indexed += 1
                except Exception:
                    pass

        # Python: requirements.txt
        reqs = root / "requirements.txt"
        if reqs.exists() and indexed == 0:
            try:
                lines = reqs.read_text(encoding="utf-8").strip().splitlines()
                deps = [
                    l.strip().split("==")[0].split(">=")[0]
                    for l in lines
                    if l.strip() and not l.startswith("#")
                ]
                if deps:
                    self._engine.ingest(
                        content=f"Python dependencies: {', '.join(deps[:30])}",
                        source="codebase_index",
                        key="index:deps:python",
                        tags={"indexed": True, "type": "dependencies", "lang": "python"},
                    )
                    indexed += 1
            except OSError:
                pass

        # Node.js: package.json
        pkg_json = root / "package.json"
        if pkg_json.exists():
            try:
                import json
                data = json.loads(pkg_json.read_text(encoding="utf-8"))
                deps = sorted(data.get("dependencies", {}).keys())
                if deps:
                    self._engine.ingest(
                        content=f"Node.js dependencies: {', '.join(deps)}",
                        source="codebase_index",
                        key="index:deps:nodejs",
                        tags={"indexed": True, "type": "dependencies", "lang": "nodejs"},
                    )
                    indexed += 1

                dev_deps = sorted(data.get("devDependencies", {}).keys())
                if dev_deps:
                    self._engine.ingest(
                        content=f"Node.js dev dependencies: {', '.join(dev_deps[:20])}",
                        source="codebase_index",
                        key="index:deps:nodejs_dev",
                        tags={"indexed": True, "type": "dependencies", "lang": "nodejs"},
                    )
                    indexed += 1
            except (OSError, json.JSONDecodeError):
                pass

        return indexed

    def _index_ci_cd(self, root: Path) -> int:
        """Index CI/CD configuration files."""
        indexed = 0

        # GitHub Actions
        workflows_dir = root / ".github" / "workflows"
        if workflows_dir.is_dir():
            workflow_files: list[str] = []
            for f in sorted(workflows_dir.glob("*.yml")) + sorted(workflows_dir.glob("*.yaml")):
                workflow_files.append(f.name)
                try:
                    content = f.read_text(encoding="utf-8", errors="replace")[:500]
                    self._engine.ingest(
                        content=f"GitHub Actions workflow {f.name}: {content}",
                        source="codebase_index",
                        key=f"index:ci:{f.name}",
                        tags={"indexed": True, "type": "ci_cd", "file": f.name},
                    )
                    indexed += 1
                except OSError:
                    pass

        return indexed


def _ast_name(node: ast.expr) -> str:
    """Extract name from an AST node."""
    if isinstance(node, ast.Name):
        return node.id
    elif isinstance(node, ast.Attribute):
        return node.attr
    return "?"
