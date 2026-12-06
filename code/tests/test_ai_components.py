"""AI components (Prompt 5): intent, screenshot extraction, LLM client, cache, usage ledger.

No test calls a live API. Offline tests use fake providers; tests over real
model answers replay the response cache in cache-only mode and are skipped
when ``python code/evaluation/ai_eval.py`` has not been run on this machine.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from audit.evidence.image_extract import IMAGE_SCHEMA, ImageExtractor, records_to_result
from audit.evidence.index import build_index
from audit.evidence.model import FileStatus, SourceKind, StateHint
from audit.identity import IdentityGraph
from audit.intent import INTENT_SCHEMA, IntentClassifier, rule_pass
from audit.io.loaders import EvidenceFile, load_dataset
from audit.llm.cache import ResponseCache
from audit.llm.client import FatalError, LLMClient, ProviderReply, RetryableError, text_block
from audit.llm.env import load_env_file
from audit.llm.factory import CacheOnlyProvider, cache_dir, task_config
from audit.llm.prompts import load_prompt
from audit.llm.schema import SchemaError, validate
from audit.llm.usage import UsageLedger, estimate_cost, load_pricing, read_entries, summarize
from audit.timeutil import parse_ts

from conftest import REAL_DATASET, REPO_ROOT

FIXTURES = REPO_ROOT / "code" / "evaluation" / "fixtures"
CHOSEN_INTENT = task_config("intent")["model"]
CHOSEN_IMAGE = task_config("image_extract")["model"]
needs_dataset = pytest.mark.skipif(not REAL_DATASET.is_dir(), reason="participant dataset not present")


class FakeProvider:
    name = "fake"

    def __init__(self, replies, model="fake-model", effort="low"):
        self.replies = list(replies)
        self.model = model
        self.effort = effort
        self.calls = 0

    def call(self, system, content, schema, max_tokens):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def ok_reply(data: dict, stop: str = "end_turn") -> ProviderReply:
    return ProviderReply(json.dumps(data), stop, input_tokens=100, output_tokens=20)


def make(tmp_path: Path, provider) -> LLMClient:
    return LLMClient(provider, ResponseCache(tmp_path / "cache"), UsageLedger(tmp_path / "ledger.jsonl", "t", {
        "models": {"fake/fake-model": {"input": 1.0, "output": 2.0}}}), sleep=lambda s: None)


def cached_client(model: str) -> LLMClient:
    """Replays real cached answers; any uncached call fails instead of reaching a provider."""
    # Test replays go to a separate ledger so they never mix with real run accounting.
    return LLMClient(CacheOnlyProvider(model, "low"), ResponseCache(cache_dir(REPO_ROOT)),
                     UsageLedger(REPO_ROOT / ".cache" / "usage" / "test-ledger.jsonl", "pytest"))


DELETION = {"authorizes_deletion": True, "request_type": "account_deletion", "rationale": "asks to delete"}
ACCESS = {"authorizes_deletion": False, "request_type": "access", "rationale": "asks for a copy"}


# ---------------------------------------------------------------- client, cache, retries


def test_cached_second_run_makes_zero_api_calls(tmp_path):
    provider = FakeProvider([ok_reply(DELETION)])
    client = make(tmp_path, provider)
    prompt = load_prompt("intent")
    args = dict(purpose="intent", item_id="x", prompt=prompt, content=[text_block("delete my account")],
                schema=INTENT_SCHEMA, max_tokens=100)
    first = client.run(**args)
    second = make(tmp_path, provider).run(**args)
    assert first.ok and not first.cache_hit and second.ok and second.cache_hit
    assert second.data == first.data and provider.calls == 1
    entries = read_entries(tmp_path / "ledger.jsonl")
    assert [e.cache_hit for e in entries] == [False, True]
    assert summarize(entries)["total"]["api_calls"] == 1


def test_cache_key_changes_with_model_prompt_and_input(tmp_path):
    prompt = load_prompt("intent")
    base = dict(purpose="intent", item_id="x", prompt=prompt, schema=INTENT_SCHEMA, max_tokens=100)
    p1 = FakeProvider([ok_reply(DELETION), ok_reply(DELETION)])
    c = make(tmp_path, p1)
    c.run(content=[text_block("a")], **base)
    c.run(content=[text_block("b")], **base)
    assert p1.calls == 2
    p2 = FakeProvider([ok_reply(DELETION)], model="other-model")
    make(tmp_path, p2).run(content=[text_block("a")], **base)
    assert p2.calls == 1


def test_retries_are_capped_at_two(tmp_path):
    p = FakeProvider([RetryableError("429"), RetryableError("529"), ok_reply(ACCESS)])
    r = make(tmp_path, p).run(purpose="intent", item_id="x", prompt=load_prompt("intent"),
                              content=[text_block("t")], schema=INTENT_SCHEMA, max_tokens=100)
    assert r.ok and p.calls == 3
    p = FakeProvider([RetryableError("a"), RetryableError("b"), RetryableError("c"), ok_reply(ACCESS)])
    r = make(tmp_path / "2", p).run(purpose="intent", item_id="x", prompt=load_prompt("intent"),
                                    content=[text_block("t")], schema=INTENT_SCHEMA, max_tokens=100)
    assert r.flagged and p.calls == 3


@pytest.mark.parametrize("replies,calls", [
    ([FatalError("400 bad request")], 1),
    ([ok_reply(DELETION, stop="refusal")], 1),
    ([ok_reply(DELETION, stop="max_tokens")], 1),
    ([ProviderReply("not json", "end_turn", 1, 1)] * 3, 3),
    ([ok_reply({"authorizes_deletion": "yes", "request_type": "access", "rationale": ""})] * 3, 3),
])
def test_failures_are_flagged_never_defaulted(tmp_path, replies, calls):
    p = FakeProvider(replies)
    clf = IntentClassifier(make(tmp_path, p))
    d = clf.classify("x", "Could you send me a copy of my data?")
    assert d.flagged and d.authorizes_deletion is None and p.calls == calls
    assert not list((tmp_path / "cache").rglob("*.json"))  # failures are never cached


def test_inconsistent_model_answer_is_flagged(tmp_path):
    p = FakeProvider([ok_reply({"authorizes_deletion": True, "request_type": "access", "rationale": "?"})])
    d = IntentClassifier(make(tmp_path, p)).classify("x", "Could you send me a copy of my data?")
    assert d.flagged and d.authorizes_deletion is None


def test_ledger_totals_equal_sum_of_entries(tmp_path):
    p = FakeProvider([ok_reply(DELETION), RetryableError("x"), ok_reply(ACCESS)])
    c = make(tmp_path, p)
    prompt = load_prompt("intent")
    for text in ("a", "b", "a"):
        c.run(purpose="intent", item_id=text, prompt=prompt, content=[text_block(text)], schema=INTENT_SCHEMA,
              max_tokens=100)
    entries = read_entries(tmp_path / "ledger.jsonl")
    s = summarize(entries)
    api = [e for e in entries if not e.cache_hit]
    assert s["total"]["api_calls"] == len(api) == 3
    assert s["total"]["cache_hits"] == sum(e.cache_hit for e in entries) == 1
    assert s["total"]["failures"] == sum(not e.ok for e in api) == 1
    assert s["total"]["input_tokens"] == sum(e.input_tokens for e in api) == 200
    assert s["total"]["output_tokens"] == sum(e.output_tokens for e in api) == 40
    assert s["total"]["cost_usd"] == pytest.approx(sum(e.cost_usd or 0 for e in api))
    assert sum(g["api_calls"] for g in s["groups"].values()) == s["total"]["api_calls"]


def test_pricing_comes_from_the_table_or_is_null():
    pricing = load_pricing()
    assert pricing["sources"]["anthropic"]["url"].startswith("https://platform.claude.com/")
    assert pricing["sources"]["google"]["url"].startswith("https://ai.google.dev/")
    assert all(src["checked_on"] for src in pricing["sources"].values())
    assert {k.split("/")[0] for k in pricing["models"]} <= set(pricing["sources"])
    # 50K in + 50K out: standard tier ($0.10 / $0.50 per MTok)
    assert estimate_cost(pricing, "anthropic", "claude-haiku-5-5", 50_000, 50_000) == pytest.approx(0.03)
    # a prompt over 100K tokens uses the long-prompt tier ($0.50 input)
    assert estimate_cost(pricing, "anthropic", "claude-haiku-5-5", 150_000, 0) == pytest.approx(0.075)
    assert estimate_cost(pricing, "anthropic", "not-a-listed-model", 10, 10) is None


def test_schema_validator():
    validate(DELETION, INTENT_SCHEMA)
    for bad in ({**DELETION, "extra": 1}, {"authorizes_deletion": True, "request_type": "account_deletion"},
                {**DELETION, "request_type": "nuke"}, {**DELETION, "authorizes_deletion": 1}):
        with pytest.raises(SchemaError):
            validate(bad, INTENT_SCHEMA)


def test_prompts_are_versioned():
    for name in ("intent", "image_extract"):
        p = load_prompt(name)
        assert p.version >= 1 and p.key.startswith(f"{name}@v{p.version}:")


def test_env_file_never_overrides_and_returns_names_only(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("FOO_TEST_KEY=secret-value\nexport BAR_TEST_KEY='x'\n# comment\n", encoding="utf-8")
    monkeypatch.setenv("BAR_TEST_KEY", "already")
    assert load_env_file(env) == ("FOO_TEST_KEY", "BAR_TEST_KEY")
    import os
    assert os.environ["BAR_TEST_KEY"] == "already" and os.environ["FOO_TEST_KEY"] == "secret-value"
    monkeypatch.delenv("FOO_TEST_KEY")


def test_dotenv_is_git_ignored():
    out = subprocess.run(["git", "check-ignore", ".env"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == ".env"


# ---------------------------------------------------------------- intent


@needs_dataset
def test_rule_pass_accepts_only_templated_deletions():
    ds = load_dataset(REAL_DATASET)
    non_deletion = json.loads((FIXTURES / "intent_labels.json").read_text(encoding="utf-8"))["non_deletion"]
    matched = {r.case_id for r in ds.deletion_requests if rule_pass(r.request_text)}
    assert len(matched) == 508 and not matched & set(non_deletion)


def test_rule_pass_never_accepts_negated_or_custom_non_deletion():
    cases = json.loads((FIXTURES / "intent_custom_cases.json").read_text(encoding="utf-8"))["cases"]
    for c in cases:
        if not c["authorizes_deletion"]:
            assert rule_pass(c["text"]) is None, c["id"]


def test_classifier_input_is_text_only():
    import inspect
    params = list(inspect.signature(IntentClassifier.classify).parameters)
    assert params == ["self", "item_id", "request_text", "use_rules"]


def _cached_or_skip(decision):
    if decision.flagged and "cache-only" in decision.rationale:
        pytest.skip("model answer not cached: run python code/evaluation/ai_eval.py first")
    return decision


@needs_dataset
def test_confusion_matrix_over_all_518():
    ds = load_dataset(REAL_DATASET)
    non_deletion = json.loads((FIXTURES / "intent_labels.json").read_text(encoding="utf-8"))["non_deletion"]
    clf = IntentClassifier(cached_client(CHOSEN_INTENT))
    matrix = {"TP": 0, "FN": 0, "FP": 0, "TN": 0}
    for r in ds.deletion_requests:
        d = _cached_or_skip(clf.classify(r.case_id, r.request_text))
        assert not d.flagged, r.case_id
        truth = r.case_id not in non_deletion
        matrix[("T" if d.authorizes_deletion == truth else "F") + ("P" if d.authorizes_deletion else "N")] += 1
    assert matrix == {"TP": 508, "FN": 0, "FP": 0, "TN": 10}


@pytest.mark.parametrize("case_id", ["custom_ko_negated", "custom_es_negated"])
def test_negated_korean_and_spanish_requests_are_not_deletions(case_id):
    case = next(c for c in json.loads((FIXTURES / "intent_custom_cases.json").read_text(encoding="utf-8"))["cases"]
                if c["id"] == case_id)
    assert rule_pass(case["text"]) is None
    d = _cached_or_skip(IntentClassifier(cached_client(CHOSEN_INTENT)).classify(case_id, case["text"]))
    assert d.method == "llm" and d.authorizes_deletion is False


# ---------------------------------------------------------------- screenshots


def _sample_vlm_output() -> dict:
    return {"screen_title": "Soo-jin Park", "product_area": "Audience Operations", "records": [
        {"resource_id": "Marketing_001", "record_kind": "marketing_profile", "user_ids": ["user_9x"],
         "emails": ["sj.park@naver.com", "not an email"], "phones": ["+82 10-5837-9451"], "names": ["Soo-jin Park"],
         "references": [], "status": "Live", "enabled": "not_shown", "restore_allowed": "not_shown",
         "identifiers_hidden": "false", "timestamps": ["15 Sep 2026 23:40 UTC"]},
        {"resource_id": "", "record_kind": "account_tombstone", "user_ids": ["user_17"], "emails": [], "phones": [],
         "names": [], "references": ["ORD-1"], "status": "", "enabled": "not_shown", "restore_allowed": "not_shown",
         "identifiers_hidden": "true", "timestamps": []},
        {"resource_id": "data_flow_1121", "record_kind": "data_flow", "user_ids": [], "emails": [], "phones": [],
         "names": [], "references": [], "status": "Healthy", "enabled": "true", "restore_allowed": "not_shown",
         "identifiers_hidden": "false", "timestamps": []},
    ]}


def test_image_records_become_validated_observations(tmp_path):
    data = _sample_vlm_output()
    validate(data, IMAGE_SCHEMA)
    ef = EvidenceFile("evidence_60", "evidence/images/x.png", "o", parse_ts("2026-09-16T07:20:00Z"), tmp_path / "x.png")
    r = records_to_result(ef, "sha", data, "fake/model image_extract@v1")
    assert r.status is FileStatus.PARSED and r.source_kind == "image" and r.units == 3
    assert r.rejected_values == 2  # "user_9x" and "not an email" are dropped by format validation
    m = next(o for o in r.observations if o.resource_id == "marketing_001")
    assert {(h.kind.value, h.value) for h in m.identifiers_found} == {("email", "sj.park@naver.com"),
                                                                      ("phone", "821058379451")}
    assert m.pii_fields_present == frozenset({"name", "email", "phone"}) and m.state_hint is StateHint.PRESENT
    assert "[weak]" in m.category_basis and m.record_time == ef.captured_at and m.source_kind is SourceKind.IMAGE
    flow = next(o for o in r.observations if o.resource_id == "data_flow_1121")
    assert flow.state_hint is StateHint.FLOW_ACTIVE and flow.pii_fields_present is None
    (mention,) = r.unresourced
    assert "user_17" in mention.references and "ORD-1" in mention.references
    with pytest.raises(SchemaError):
        validate({**data, "records": [{**data["records"][0], "owner": "user_09"}]}, IMAGE_SCHEMA)


@needs_dataset
def test_cached_screenshot_outputs_validate_against_schema():
    ds = load_dataset(REAL_DATASET)
    extractor = ImageExtractor(cached_client(CHOSEN_IMAGE))
    images = [ef for ef in ds.evidence_files if ef.abs_path.suffix == ".png"]
    assert len(images) == 11
    for ef in images:
        out = extractor.extract(ef, ef.abs_path.read_bytes())
        if "__error__" in out:
            pytest.skip("screenshot answers not cached: run python code/evaluation/ai_eval.py first")
        validate(out, IMAGE_SCHEMA)
        result = records_to_result(ef, "sha", out, "cached")
        assert result.status is FileStatus.PARSED
        assert all(o.resource_id and o.record_time == ef.captured_at for o in result.observations)


@needs_dataset
def test_marketing_001_conflict_with_real_screenshot_observations():
    ds = load_dataset(REAL_DATASET)
    graph = IdentityGraph.build(ds.user_identities, ds.user_audit_log)
    extractor = ImageExtractor(cached_client(CHOSEN_IMAGE))
    idx = build_index(ds.evidence_files, ds.system_activity, graph, image_extractor=extractor)
    if any(f.status is FileStatus.FAILED and f.parser == "vlm" for f in idx.files):
        pytest.skip("screenshot answers not cached: run python code/evaluation/ai_eval.py first")
    conflict = idx.conflicts["marketing_001"]
    assert conflict.users == ("user_09",)
    assert len(conflict.groups) == 2
    assert any("email:sj.park@naver.com" in g for g in conflict.groups)
    assert {link.observation.source_id for link in conflict.links} == {"activity_4008", "evidence_60"}


def test_cache_only_client_never_calls_a_provider(tmp_path):
    client = LLMClient(CacheOnlyProvider("m", "low"), ResponseCache(tmp_path), UsageLedger(tmp_path / "l", "t", {}))
    d = IntentClassifier(client).classify("x", "Could you send me a copy of my data?")
    assert d.flagged and "cache-only" in d.rationale


def test_console_status_labels_map_to_flow_and_restore_states():
    """Regression (status vocabulary): a "Healthy" connector chip is an active flow, not mere presence."""
    from audit.evidence.image_extract import _state
    from audit.evidence.model import DATA_FLOW, StateHint

    def rec(status, kind="data_flow", enabled="not_shown", restore="not_shown"):
        return {"record_kind": kind, "enabled": enabled, "restore_allowed": restore, "status": status}

    for label in ("Healthy", " running ", "ENABLED", "Active"):
        assert _state(rec(label), DATA_FLOW) is StateHint.FLOW_ACTIVE
    for label in ("Paused", "Disabled", "Stopped"):
        assert _state(rec(label), DATA_FLOW) is StateHint.FLOW_DISABLED
    assert _state(rec("Degraded since 09:00"), DATA_FLOW) is StateHint.PRESENT  # unknown label: no guess
    assert _state(rec("Healthy", enabled="false"), DATA_FLOW) is StateHint.FLOW_DISABLED  # explicit field wins
    assert _state(rec("Restorable", "backup_archive"), "BACKUP_ARCHIVE") is StateHint.RESTORE_ALLOWED
    assert _state(rec("Restore blocked", "backup_archive"), "BACKUP_ARCHIVE") is StateHint.RESTORE_BLOCKED
    assert _state(rec("Healthy", "user_profile"), "USER_PROFILE") is StateHint.PRESENT
