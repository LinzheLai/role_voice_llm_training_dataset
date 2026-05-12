from __future__ import annotations

from pathlib import Path
from typing import Any


def require_file(path: Path, label: str) -> list[str]:
    if path.exists():
        return []
    return [f"Missing {label}: {path}"]


def ensure_list(value: Any, label: str) -> list[str]:
    if isinstance(value, list):
        return []
    return [f"{label} should be a JSON list."]


def relative_project_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()
