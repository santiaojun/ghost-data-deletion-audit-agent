"""Gemini comparison provider: response mapping, errors, ledger separation (offline)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

genai_errors = pytest.importorskip("google.genai.errors")

from audit.intent import INTENT_SCHEMA  # noqa: E402
from audit.llm.client import FatalError, GeminiProvider, RetryableError, png_block, text_block  # noqa: E402
from audit.llm.factory import CacheOnlyProvider, ledger_path  # noqa: E402
from audit.llm.usage import estimate_cost, load_pricing  # noqa: E402

from conftest import REPO_ROOT  # noqa: E402


def response(text="{}", finish="STOP", prompt=100, out=20, thoughts=30, cached=0, blocked=None, thought_text=None):
    parts = [SimpleNamespace(text=text, thought=False)]
    if thought_text:
        parts.insert(0, SimpleNamespace(text=thought_text, thought=True))
    return SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=finish), content=SimpleNamespace(parts=parts))],
        prompt_feedback=SimpleNamespace(block_reason=blocked) if blocked else None,
        usage_metadata=SimpleNamespace(prompt_token_count=prompt, candidates_token_count=out,
                                       thoughts_token_count=thoughts, cached_content_token_count=cached))


class FakeModels:
    def __init__(self, outcome):
        self.outcome = outcome
        self.kwargs = None

    def generate_content(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def provider(outcome) -> tuple[GeminiProvider, FakeModels]:
    models = FakeModels(outcome)
    return GeminiProvider("gemini-3.5-flash-lite", "low", client=SimpleNamespace(models=models)), models


def test_request_uses_schema_temperature_zero_and_low_thinking():
    p, models = provider(response('{"a": 1}'))
    p.call("system text", [text_block("hello"), png_block(b"\x89PNG fake")], INTENT_SCHEMA, 500)
    cfg = models.kwargs["config"]
    assert models.kwargs["model"] == "gemini-3.5-flash-lite"
    assert cfg.temperature == 0 and cfg.max_output_tokens == 500 and cfg.response_json_schema == INTENT_SCHEMA
    assert cfg.response_mime_type == "application/json" and cfg.system_instruction == "system text"
    assert str(cfg.thinking_config.thinking_level).endswith("LOW")
    parts = models.kwargs["contents"][0].parts
    assert parts[0].text == "hello" and parts[1].inline_data.mime_type == "image/png"


def test_reply_excludes_thoughts_and_bills_thinking_as_output():
    p, _ = provider(response('{"ok": true}', prompt=1000, out=40, thoughts=60, cached=200, thought_text="hmm"))
    reply = p.call("s", [text_block("x")], INTENT_SCHEMA, 100)
    assert reply.text == '{"ok": true}' and reply.stop_reason == "end_turn"
    assert (reply.input_tokens, reply.output_tokens, reply.cache_read_input_tokens) == (800, 100, 200)


@pytest.mark.parametrize("finish,blocked,stop", [
    ("MAX_TOKENS", None, "max_tokens"), ("SAFETY", None, "refusal"), ("STOP", "SAFETY", "refusal")])
def test_finish_reasons_map_to_stop_reasons(finish, blocked, stop):
    p, _ = provider(response(finish=finish, blocked=blocked))
    assert p.call("s", [text_block("x")], INTENT_SCHEMA, 100).stop_reason == stop


@pytest.mark.parametrize("error,kind", [
    (genai_errors.ClientError(429, {"error": {"message": "rate"}}), RetryableError),
    (genai_errors.ServerError(503, {"error": {"message": "busy"}}), RetryableError),
    (genai_errors.ClientError(400, {"error": {"message": "bad"}}), FatalError),
    (TimeoutError("slow"), RetryableError),
])
def test_errors_are_classified(error, kind):
    p, _ = provider(error)
    with pytest.raises(kind):
        p.call("s", [text_block("x")], INTENT_SCHEMA, 100)


def test_gemini_calls_have_their_own_ledger_and_prices():
    assert ledger_path(REPO_ROOT, "google") != ledger_path(REPO_ROOT, "anthropic")
    assert ledger_path(REPO_ROOT, "google").name == "ledger_google.jsonl"
    pricing = load_pricing()
    assert estimate_cost(pricing, "google", "gemini-3.5-flash-lite", 1_000_000, 1_000_000) == pytest.approx(2.80)
    assert estimate_cost(pricing, "google", "gemini-4-argon", 1_000_000, 0) == pytest.approx(2.00)
    with pytest.raises(FatalError, match="GEMINI_API_KEY"):
        CacheOnlyProvider("gemini-3.8-flash", "low", "google").call("s", [], {}, 1)
