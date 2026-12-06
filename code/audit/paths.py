"""Location of the local caches (model answers, usage ledger, parsed evidence).

Default: ``<repo>/.cache``. ``AUDIT_CACHE_DIR`` (set by ``main.py --cache-dir``)
moves all three caches together, e.g. to a fresh directory for a measured
final run or to a copied cache for a reproduction without API calls.
"""

from __future__ import annotations

import os
from pathlib import Path

CACHE_ENV = "AUDIT_CACHE_DIR"


def cache_root(repo_root: Path) -> Path:
    override = os.environ.get(CACHE_ENV, "").strip()
    return Path(override).resolve() if override else repo_root / ".cache"
