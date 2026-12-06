"""Credentials come from the environment only.

``load_env_file`` copies KEY=VALUE lines from the repository's uncommitted
``.env`` into ``os.environ`` for keys that are not already set. It never
prints, logs or returns a value; callers only learn which keys exist.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_env_file(path: Path) -> tuple[str, ...]:
    """Load ``path`` if it exists; return the names (never values) it defined."""
    if not path.is_file():
        return ()
    names = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
        names.append(key)
    return tuple(names)


def has_key(name: str) -> bool:
    return bool(os.environ.get(name, "").strip())
