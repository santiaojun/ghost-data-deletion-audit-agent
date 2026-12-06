"""Response cache for model calls, under ``<repo>/.cache/llm/``.

Key = sha256 of (provider, model, prompt key incl. version, effort, schema,
input content hash). Only schema-valid successful responses are stored, so
a failed or invalid call is retried next run instead of being replayed.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def cache_key(provider: str, model: str, prompt_key: str, effort: str, schema: dict, content_hash: str) -> str:
    material = json.dumps({"provider": provider, "model": model, "prompt": prompt_key, "effort": effort,
                           "schema": schema, "input": content_hash}, sort_keys=True)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, directory: Path):
        self.directory = directory

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, key: str, record: dict) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
