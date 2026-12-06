"""Build LLM clients with the repository's cache and usage-ledger locations.

Without an API key the client runs in cache-only mode: cached answers are
replayed and every uncached call fails (and is flagged) without contacting
any provider.
"""

from __future__ import annotations

import json
from pathlib import Path

from audit.llm import clock
from audit.llm.cache import ResponseCache
from audit.llm.client import AnthropicProvider, FatalError, GeminiProvider, LLMClient
from audit.llm.env import has_key, load_env_file
from audit.llm.usage import UsageLedger
from audit.paths import cache_root


def cache_dir(repo_root: Path) -> Path:
    return cache_root(repo_root) / "llm"


# Each provider has its own ledger file, so comparison runs on one provider never
# mix with another's totals.
_PROVIDER_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "google": "GEMINI_API_KEY"}


def ledger_path(repo_root: Path, provider: str = "anthropic") -> Path:
    name = "ledger.jsonl" if provider == "anthropic" else f"ledger_{provider}.jsonl"
    return cache_root(repo_root) / "usage" / name


class CacheOnlyProvider:
    """Stands in for a provider when no credentials are configured."""

    def __init__(self, model: str, effort: str, name: str = "anthropic"):
        self.name = name
        self.model = model
        self.effort = effort

    def call(self, system, content, schema, max_tokens):
        raise FatalError(f"{_PROVIDER_KEYS[self.name]} is not set; cache-only mode")


MODELS_PATH = Path(__file__).resolve().parents[2] / "config" / "models.json"


def task_config(task: str, path: Path = MODELS_PATH) -> dict:
    """Provider, model, effort and prompt chosen for an AI task (see code/config/models.json)."""
    return json.loads(path.read_text(encoding="utf-8"))["tasks"][task]


def make_task_client(repo_root: Path, task: str, run_id: str | None = None) -> LLMClient:
    cfg = task_config(task)
    return make_client(repo_root, cfg["model"], cfg["effort"], run_id, provider=cfg["provider"])


def make_client(repo_root: Path, model: str, effort: str = "low", run_id: str | None = None,
                provider: str = "anthropic") -> LLMClient:
    if provider not in _PROVIDER_KEYS:
        raise ValueError(f"unsupported provider {provider!r}")
    load_env_file(repo_root / ".env")
    if not has_key(_PROVIDER_KEYS[provider]):
        impl = CacheOnlyProvider(model, effort, provider)
    elif provider == "anthropic":
        impl = AnthropicProvider(model, effort)
    else:
        impl = GeminiProvider(model, effort)
    run = run_id or f"run-{int(clock.wall_time())}"
    return LLMClient(impl, ResponseCache(cache_dir(repo_root)), UsageLedger(ledger_path(repo_root, provider), run))
