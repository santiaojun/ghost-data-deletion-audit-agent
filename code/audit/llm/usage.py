"""Append-only usage ledger: one JSON line per model call or cache hit.

Each entry records provider, model, purpose, input and output tokens, prompt
cache tokens, whether the response came from our response cache (no API
call), latency and an estimated cost. Costs come only from
``code/config/pricing.json`` (official source URL and check date inside);
a model missing from that table gets ``cost_usd: null``, never a guess.

Wall-clock timestamps appear here (run metadata) and never in output.csv.
Entries carry item IDs (case_id / file_id), never personal data.
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from audit.llm.clock import wall_time

PRICING_PATH = Path(__file__).resolve().parents[2] / "config" / "pricing.json"


@dataclass(frozen=True)
class UsageEntry:
    ts: float
    run_id: str
    provider: str
    model: str
    purpose: str
    item_id: str
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    cache_hit: bool  # served from our response cache: no API call was made
    latency_ms: int
    ok: bool
    error: str
    cost_usd: float | None
    prompt: str = ""  # prompt name@version:hash (entries written before 2026-10-25 lack it)


def load_pricing(path: Path = PRICING_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def estimate_cost(pricing: dict, provider: str, model: str, input_tokens: int, output_tokens: int,
                  cache_write: int = 0, cache_read: int = 0) -> float | None:
    row = pricing.get("models", {}).get(f"{provider}/{model}")
    if row is None or row.get("input") is None:
        return None
    prompt = input_tokens + cache_write + cache_read
    threshold = row.get("long_prompt_threshold_tokens")
    if threshold is not None and prompt > threshold:
        row = {**row, **row["long_prompt"]}
    total = (input_tokens * row["input"] + output_tokens * row["output"]
             + cache_write * row.get("cache_write_5m", row["input"]) + cache_read * row.get("cache_read", 0.0))
    return round(total / 1_000_000, 8)


class UsageLedger:
    """Thread-safe append-only JSONL writer."""

    def __init__(self, path: Path, run_id: str, pricing: dict | None = None):
        self.path = path
        self.run_id = run_id
        self.pricing = pricing if pricing is not None else load_pricing()
        self._lock = threading.Lock()

    def record(self, *, provider: str, model: str, purpose: str, item_id: str, input_tokens: int = 0,
               output_tokens: int = 0, cache_creation_input_tokens: int = 0, cache_read_input_tokens: int = 0,
               cache_hit: bool, latency_ms: int, ok: bool, error: str = "", prompt: str = "") -> UsageEntry:
        cost = 0.0 if cache_hit else estimate_cost(self.pricing, provider, model, input_tokens, output_tokens,
                                                   cache_creation_input_tokens, cache_read_input_tokens)
        entry = UsageEntry(wall_time(), self.run_id, provider, model, purpose, item_id, input_tokens,
                           output_tokens, cache_creation_input_tokens, cache_read_input_tokens, cache_hit,
                           latency_ms, ok, error, cost, prompt)
        line = json.dumps(asdict(entry), sort_keys=True)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return entry


def read_entries(path: Path) -> list[UsageEntry]:
    if not path.is_file():
        return []
    return [UsageEntry(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(entries: list[UsageEntry]) -> dict:
    """Totals per (provider, model, purpose) and overall. Costs sum only known prices."""
    groups: dict[tuple[str, str, str], dict] = defaultdict(lambda: {
        "api_calls": 0, "cache_hits": 0, "failures": 0, "input_tokens": 0, "output_tokens": 0,
        "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "cost_usd": 0.0, "unpriced_calls": 0})
    for e in entries:
        g = groups[(e.provider, e.model, e.purpose)]
        if e.cache_hit:
            g["cache_hits"] += 1
            continue
        g["api_calls"] += 1
        g["failures"] += 0 if e.ok else 1
        g["input_tokens"] += e.input_tokens
        g["output_tokens"] += e.output_tokens
        g["cache_creation_input_tokens"] += e.cache_creation_input_tokens
        g["cache_read_input_tokens"] += e.cache_read_input_tokens
        if e.cost_usd is None:
            g["unpriced_calls"] += 1
        else:
            g["cost_usd"] += e.cost_usd
    total = {k: sum(g[k] for g in groups.values()) for k in (
        "api_calls", "cache_hits", "failures", "input_tokens", "output_tokens", "cache_creation_input_tokens",
        "cache_read_input_tokens", "cost_usd", "unpriced_calls")}
    total["cost_usd"] = round(total["cost_usd"], 6)
    for g in groups.values():
        g["cost_usd"] = round(g["cost_usd"], 6)
    return {"groups": {"/".join(k): v for k, v in sorted(groups.items())}, "total": total}
