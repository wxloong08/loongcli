from __future__ import annotations
import os
from pathlib import Path

CONTEXT_FILENAMES = ("AGENTS.md", "LOONG.md")
CONTEXT_FILENAME = "LOONG.md"


def _pick_context_file(directory: Path) -> Path | None:
    """同一目录优先加载 AGENTS.md，不存在时再兜底加载 LOONG.md（不重复加载两份）。"""
    for name in CONTEXT_FILENAMES:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def find_project_context_files(start: Path | None = None) -> list[Path]:
    """Walk up from start dir to git root (or filesystem root), collecting AGENTS.md / LOONG.md.
    Returns paths ordered from outermost (user-level) to innermost (closest to CWD).
    """
    found: list[Path] = []

    user_file = _pick_context_file(Path.home() / ".loongcli")
    if user_file is not None:
        found.append(user_file)
    user_resolved = user_file.resolve() if user_file is not None else None

    start = (start or Path.cwd()).resolve()

    project_files: list[Path] = []
    current = start
    while True:
        candidate = _pick_context_file(current)
        if candidate is not None and candidate != user_resolved:
            project_files.append(candidate)
        if (current / ".git").exists():
            break
        parent = current.parent
        if parent == current:
            break
        current = parent

    project_files.reverse()
    found.extend(project_files)
    return found


def load_project_context(start: Path | None = None) -> str:
    """Load and concatenate all project context files into a single context string."""
    files = find_project_context_files(start)
    if not files:
        return ""

    sections: list[str] = []
    for f in files:
        try:
            content = f.read_text(encoding="utf-8").strip()
            if content:
                rel = _describe_path(f)
                sections.append(f"<!-- {rel} -->\n{content}")
        except OSError:
            continue

    return "\n\n".join(sections)


def _describe_path(p: Path) -> str:
    home = Path.home()
    try:
        return f"~/{p.relative_to(home).as_posix()}"
    except ValueError:
        cwd = Path.cwd()
        try:
            return p.relative_to(cwd).as_posix()
        except ValueError:
            return str(p)
