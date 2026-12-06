"""Provider wrappers with caching, schema validation, retries and usage logging.

Contract for callers: ``LLMClient.run`` returns an ``LLMResult``. When the
model cannot produce a schema-valid answer (transport errors after retries,
refusal, truncation, invalid JSON) the result has ``ok=False`` and
``flagged=True``; callers must surface that as a flagged case and never fall
back to a default decision such as COMPLETE or NOT_APPLICABLE.

Determinism: sampling parameters (``temperature``) are rejected by the
Messages API since 2026-10-21, so "temperature 0" cannot be requested.
Reproducibility comes from the response cache instead: a cached answer is
replayed byte-for-byte on every later run.

Retries: the SDK's own retry is disabled; this module retries at most twice
(three attempts) on rate limits, server errors, timeouts, connection errors
and schema-invalid output. Client errors (400/401/403/404) fail at once.
Every attempt is written to the usage ledger.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Sequence

from audit.llm import clock
from audit.llm.cache import ResponseCache, cache_key
from audit.llm.prompts import Prompt
from audit.llm.schema import SchemaError, validate
from audit.llm.usage import UsageLedger

MAX_RETRIES = 2
TIMEOUT_SECONDS = 60.0


@dataclass(frozen=True)
class LLMResult:
    ok: bool
    data: dict | None
    provider: str
    model: str
    cache_hit: bool
    error: str = ""

    @property
    def flagged(self) -> bool:
        return not self.ok


@dataclass(frozen=True)
class ProviderReply:
    text: str
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


class RetryableError(Exception):
    pass


class FatalError(Exception):
    pass


def text_block(text: str) -> dict:
    return {"type": "text", "text": text}


def png_block(data: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.standard_b64encode(data).decode("ascii")}}


def content_hash(blocks: Sequence[dict]) -> str:
    return hashlib.sha256(json.dumps(list(blocks), sort_keys=True).encode("utf-8")).hexdigest()


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str, effort: str = "low", timeout: float = TIMEOUT_SECONDS):
        import anthropic  # imported lazily so offline code paths need no SDK

        self._anthropic = anthropic
        self.model = model
        self.effort = effort
        # Credentials come from ANTHROPIC_API_KEY in the environment; never passed or logged here.
        self._client = anthropic.Anthropic(timeout=timeout, max_retries=0)

    def call(self, system: str, content: Sequence[dict], schema: dict, max_tokens: int) -> ProviderReply:
        a = self._anthropic
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": list(content)}],
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            )
        except (a.RateLimitError, a.InternalServerError, a.APITimeoutError, a.APIConnectionError) as exc:
            raise RetryableError(type(exc).__name__) from exc
        except a.APIStatusError as exc:
            if exc.status_code in (408, 409, 529) or exc.status_code >= 500:
                raise RetryableError(f"{type(exc).__name__} {exc.status_code}") from exc
            raise FatalError(f"{type(exc).__name__} {exc.status_code}: {exc.message}") from exc
        text = "".join(b.text for b in response.content if b.type == "text")
        u = response.usage
        return ProviderReply(text, response.stop_reason or "", u.input_tokens, u.output_tokens,
                             u.cache_creation_input_tokens or 0, u.cache_read_input_tokens or 0)


_GEMINI_REFUSALS = frozenset({"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "IMAGE_SAFETY",
                              "IMAGE_PROHIBITED_CONTENT"})


def _transport_errors() -> tuple[type[BaseException], ...]:
    """Network-level exception types of whichever HTTP library google-genai uses."""
    import importlib

    found: list[type[BaseException]] = [TimeoutError, ConnectionError]
    for name in ("httpx", "httpx2"):
        try:
            found.append(importlib.import_module(name).TransportError)
        except (ImportError, AttributeError):
            pass
    return tuple(found)


class GeminiProvider:
    """Google Gemini through the official ``google-genai`` SDK (comparison provider).

    Gemini accepts sampling parameters, so it runs at temperature 0. Output
    is constrained with ``response_json_schema``; thinking level LOW mirrors
    the Anthropic runs' ``effort: low``. Billed output = candidate tokens +
    thinking tokens. The SDK's own retries are disabled (this module retries).
    """

    name = "google"
    _THINKING = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "minimal": "MINIMAL"}

    def __init__(self, model: str, effort: str = "low", timeout: float = TIMEOUT_SECONDS, client=None):
        import os

        from google import genai
        from google.genai import errors, types

        self._types, self._errors = types, errors
        self._transport = _transport_errors()
        self.model = model
        self.effort = effort
        # Credentials come from GEMINI_API_KEY in the environment; never logged here.
        # ``client`` lets tests inject a stand-in for the SDK client.
        self._client = client or genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options=types.HttpOptions(timeout=int(timeout * 1000),
                                           retry_options=types.HttpRetryOptions(attempts=1)))

    def _part(self, block: dict):
        t = self._types
        if block["type"] == "text":
            return t.Part.from_text(text=block["text"])
        src = block["source"]
        return t.Part.from_bytes(data=base64.standard_b64decode(src["data"]), mime_type=src["media_type"])

    def call(self, system: str, content: Sequence[dict], schema: dict, max_tokens: int) -> ProviderReply:
        t, e = self._types, self._errors
        config = t.GenerateContentConfig(
            system_instruction=system, temperature=0, max_output_tokens=max_tokens,
            response_mime_type="application/json", response_json_schema=schema,
            thinking_config=t.ThinkingConfig(thinking_level=self._THINKING[self.effort]))
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=[t.Content(role="user", parts=[self._part(b) for b in content])],
                config=config)
        except e.ServerError as exc:
            raise RetryableError(f"ServerError {exc.code}") from exc
        except e.ClientError as exc:
            if exc.code in (408, 429):
                raise RetryableError(f"ClientError {exc.code}") from exc
            raise FatalError(f"ClientError {exc.code}: {exc.message}") from exc
        except self._transport as exc:
            raise RetryableError(type(exc).__name__) from exc
        u = response.usage_metadata
        input_tokens = (u.prompt_token_count or 0) if u else 0
        output_tokens = ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0
        cached = (u.cached_content_token_count or 0) if u else 0
        blocked = response.prompt_feedback is not None and response.prompt_feedback.block_reason is not None
        finish = response.candidates[0].finish_reason if response.candidates else None
        finish_name = getattr(finish, "name", str(finish or ""))
        if blocked or finish_name in _GEMINI_REFUSALS or not response.candidates:
            stop = "refusal"
        elif finish_name == "MAX_TOKENS":
            stop = "max_tokens"
        else:
            stop = "end_turn"
        text = "".join(p.text for p in (response.candidates[0].content.parts or [])
                       if p.text and not p.thought) if response.candidates and response.candidates[0].content else ""
        # cached_content tokens are part of prompt_token_count; bill them at the cache rate.
        return ProviderReply(text, stop, input_tokens - cached, output_tokens, 0, cached)


@dataclass
class LLMClient:
    provider: Any  # AnthropicProvider or a test double with .name/.model/.effort/.call
    cache: ResponseCache
    ledger: UsageLedger
    max_retries: int = MAX_RETRIES
    sleep: Any = field(default=clock.sleep)

    def run(self, *, purpose: str, item_id: str, prompt: Prompt, content: Sequence[dict], schema: dict,
            max_tokens: int) -> LLMResult:
        p = self.provider
        key = cache_key(p.name, p.model, prompt.key, p.effort, schema, content_hash(content))
        cached = self.cache.get(key)
        if cached is not None:
            try:
                validate(cached["data"], schema)
                self.ledger.record(provider=p.name, model=p.model, purpose=purpose, item_id=item_id,
                                   cache_hit=True, latency_ms=0, ok=True, prompt=prompt.key)
                return LLMResult(True, cached["data"], p.name, p.model, cache_hit=True)
            except (SchemaError, KeyError):
                pass  # stale or edited cache entry: call again

        error = ""
        for attempt in range(self.max_retries + 1):
            started = clock.monotonic()
            reply, retry = None, False
            try:
                reply = p.call(prompt.body, content, schema, max_tokens)
            except RetryableError as exc:
                error, retry = f"retryable: {exc}", True
            except FatalError as exc:
                error = f"fatal: {exc}"
            latency = int((clock.monotonic() - started) * 1000)
            if reply is None:
                self.ledger.record(provider=p.name, model=p.model, purpose=purpose, item_id=item_id,
                                   cache_hit=False, latency_ms=latency, ok=False, error=error,
                                   prompt=prompt.key)
                if retry and attempt < self.max_retries:
                    self.sleep(2 ** attempt)
                    continue
                break
            data, error, retry = self._parse(reply, schema)
            self.ledger.record(provider=p.name, model=p.model, purpose=purpose, item_id=item_id,
                               input_tokens=reply.input_tokens, output_tokens=reply.output_tokens,
                               cache_creation_input_tokens=reply.cache_creation_input_tokens,
                               cache_read_input_tokens=reply.cache_read_input_tokens,
                               cache_hit=False, latency_ms=latency, ok=data is not None, error=error,
                               prompt=prompt.key)
            if data is not None:
                self.cache.put(key, {"provider": p.name, "model": p.model, "prompt": prompt.key,
                                     "purpose": purpose, "data": data})
                return LLMResult(True, data, p.name, p.model, cache_hit=False)
            if not retry or attempt >= self.max_retries:
                break
        return LLMResult(False, None, p.name, p.model, cache_hit=False, error=error)

    @staticmethod
    def _parse(reply: ProviderReply, schema: dict) -> tuple[dict | None, str, bool]:
        """(data, error, retryable)."""
        if reply.stop_reason == "refusal":
            return None, "refusal", False
        if reply.stop_reason == "max_tokens":
            return None, "truncated at max_tokens", False
        try:
            data = json.loads(reply.text)
            validate(data, schema)
        except (json.JSONDecodeError, SchemaError) as exc:
            return None, f"invalid output: {exc}", True
        return data, "", False
