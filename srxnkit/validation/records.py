"""File names and JSON records that keep their history.

A record written again with different content does not replace the old one
silently: the previous revision is kept under ``.history/`` beside it, and the
new one is written atomically.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

__all__ = ["file_stem", "write_json", "write_json_preserving"]


def _history_path(path: Path) -> Path:
    history = path.parent / ".history"
    history.mkdir(parents=True, exist_ok=True)
    for revision in range(1, 1_000_000):
        candidate = history / f"{path.stem}.rev{revision:04d}{path.suffix}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"too many revisions for {path}")


_NOT_IN_FILE_NAMES = re.compile(r'[<>:"/\\|?*\s\x00-\x1f]')


def file_stem(name: str) -> str:
    """``name`` usable as a file name on every platform: the characters
    Windows or POSIX refuse, and white space, become ``_`` (a dangling-bond
    site ``Si*#1`` is written as ``Si_#1``)."""
    return _NOT_IN_FILE_NAMES.sub("_", str(name))


def write_json_preserving(path: str | Path, value: Any, *, indent: int = 2,
                          default: Callable = str) -> Path:
    """Atomically write JSON, preserving a different previous revision."""
    return write_json(path, value, preserve=True, indent=indent, default=default)


def write_json(path: str | Path, value: Any, *, preserve: bool, indent: int = 2,
               default: Callable = str) -> Path:
    """Atomically write JSON.  A different record already there is kept under
    ``.history/`` with ``preserve``, and replaced without."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=indent, default=default)
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if old == text:
            return path
        if preserve:
            shutil.copy2(path, _history_path(path))
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    return path
