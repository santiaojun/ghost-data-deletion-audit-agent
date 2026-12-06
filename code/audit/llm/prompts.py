"""Versioned prompts stored as ``code/prompts/<name>.md``.

File format::

    ---
    name: intent
    version: 1
    ---
    <system prompt text>

The cache key uses ``name@version`` plus a hash of the body, so editing a
prompt without bumping its version still invalidates cached answers.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
_FRONT = re.compile(r"\A---\n(?P<meta>.*?)\n---\n(?P<body>.*)\Z", re.S)


@dataclass(frozen=True)
class Prompt:
    name: str
    version: int
    body: str

    @property
    def key(self) -> str:
        digest = hashlib.sha256(self.body.encode("utf-8")).hexdigest()[:12]
        return f"{self.name}@v{self.version}:{digest}"


def load_prompt(name: str, directory: Path = PROMPT_DIR) -> Prompt:
    text = (directory / f"{name}.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    m = _FRONT.match(text)
    if m is None:
        raise ValueError(f"prompt {name}: missing front matter")
    meta = dict(line.split(":", 1) for line in m.group("meta").splitlines() if ":" in line)
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    if meta.get("name") != name:
        raise ValueError(f"prompt {name}: front matter name is {meta.get('name')!r}")
    return Prompt(name, int(meta["version"]), m.group("body").strip())
