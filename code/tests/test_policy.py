"""Policy per kept resource (Prompt 7): category -> rule -> required state -> finding / verification."""

from __future__ import annotations

import pytest

from audit.evidence.index import ResourceCategory
from audit.evidence.model import IdentifierHit, Observation, SourceKind, StateHint
from audit.identity import IdType
from audit.io.loaders import DeletionRule
from audit.policy import PolicyError, assess, rules_by_category
from audit.state import StateIndex
from audit.status import PROOF_CITABLE, PROOF_UNCITABLE, PROOF_UNKNOWN
from audit.timeutil import parse_ts

T = parse_ts
AUDIT = T("2026-09-30T12:00:00Z")
EMAIL = IdentifierHit(IdType.EMAIL, "a@example.com", "email")
HASH = IdentifierHit(IdType.EMAIL_HASH, "ab" * 32, "email_hash")
UID = IdentifierHit(IdType.USER_ID, "user_1", "customer_reference")

RULES = rules_by_category([
    DeletionRule("rule_01", "USER_PROFILE", "Always", "DELETE"),
    DeletionRule("rule_05", "SUPPORT_MESSAGE", "shared context", "REDACT"),
    DeletionRule("rule_07", "ANALYTICS_PROFILE", "attributable", "ANONYMIZE"),
    DeletionRule("rule_12", "SECURITY_AUDIT_LOG", "within retention", "RETAIN"),
    DeletionRule("rule_14", "BACKUP_ARCHIVE", "restore can be blocked", "RETAIN"),
    DeletionRule("rule_15", "ACCOUNT_TOMBSTONE", "only user_id", "REDACT"),
])


class FakeIndex:
    def __init__(self, categories, by_resource=None):
        self._cats = categories
        self.by_resource = by_resource or {}

    def category_at(self, rid, audit_at):
        cat, basis = self._cats[rid]
        return ResourceCategory(rid, cat, basis, ((cat, basis),))


def obs(rid, hint, at="2026-09-20T00:00:00Z", pii=None, ids=(), manifest=None, source="evidence_1", fields=()):
    return Observation(source, SourceKind.JSON_BUNDLE, "x_service", "c", "c", rid, "X", "test", tuple(ids),
                       None if pii is None else frozenset(pii), hint, tuple(fields), T(at), T(manifest or at), "r")


def run(rid, category, observations, basis="explicit", index_obs=None):
    sidx = StateIndex.build(observations, (), (), {})
    index = FakeIndex({rid: (category, basis)}, index_obs)
    return assess(rid, "x_service", sidx.resource_state(rid, AUDIT), index, RULES, AUDIT)


def ops(a):
    return ([f.operation for f in a.findings], list(a.remediations), [v.operation for v in a.verifications])


def test_duplicate_rules_for_one_category_are_rejected():
    with pytest.raises(PolicyError):
        rules_by_category([DeletionRule("a", "X", "", "DELETE"), DeletionRule("b", "X", "", "REDACT")])


def test_delete_present_is_a_cited_finding():
    a = run("account_1", "USER_PROFILE", [obs("account_1", StateHint.PRESENT, pii={"email"}, ids=[EMAIL])])
    assert ops(a) == (["REPORT_REMAINING_RECORD"], ["DELETE_RECORD"], ["VERIFY_RECORD_ABSENT"])
    assert a.findings[0].proof.source_id == "evidence_1" and a.proof_level == PROOF_CITABLE
    assert (a.rule_id, a.action, a.category_basis) == ("rule_01", "DELETE", "explicit")


def test_delete_absent_is_verified_with_proof():
    a = run("account_1", "USER_PROFILE", [obs("account_1", StateHint.ABSENT)])
    assert ops(a) == ([], [], ["VERIFY_RECORD_ABSENT"]) and a.verifications[0].proof.source_id == "evidence_1"


def test_uncitable_violation_is_not_a_finding():
    a = run("account_1", "USER_PROFILE",
            [obs("account_1", StateHint.PRESENT, pii={"email"}, manifest="2026-10-05T00:00:00Z")])
    assert ops(a) == ([], [], ["VERIFY_RECORD_ABSENT"]) and a.proof_level == PROOF_UNCITABLE
    assert "violation_not_citable" in a.diagnostics


def test_unknown_state_gives_future_verification_only():
    a = run("account_1", "USER_PROFILE", [])
    assert ops(a) == ([], [], ["VERIFY_RECORD_ABSENT"]) and a.proof_level == PROOF_UNKNOWN
    assert a.verifications[0].proof is None


@pytest.mark.parametrize("category", ["UNDETERMINED", "CONFLICTED"])
def test_undecided_category_is_excluded_never_deleted(category):
    a = run("support_1", category, [obs("support_1", StateHint.PRESENT, pii={"email"})])
    assert a.excluded == f"category_{category.lower()}" and ops(a) == ([], [], [])


def test_weak_category_basis_is_recorded():
    a = run("support_1", "SUPPORT_MESSAGE", [obs("support_1", StateHint.PRESENT, pii={"email"}, ids=[EMAIL])],
            basis="weak evidence only")
    assert a.category_basis == "weak evidence only" and a.action == "REDACT"


def test_redact_allows_only_the_stable_user_id():
    exposed = run("support_1", "SUPPORT_MESSAGE", [obs("support_1", StateHint.PRESENT, pii={"email"}, ids=[EMAIL])])
    assert ops(exposed) == (["REPORT_EXPOSED_PII"], ["REDACT_RECORD"], ["VERIFY_RECORD_REDACTED"])
    redacted = run("support_1", "SUPPORT_MESSAGE", [obs("support_1", StateHint.PRESENT, pii=set(), ids=[UID])])
    assert ops(redacted) == ([], [], ["VERIFY_RECORD_REDACTED"]) and redacted.proof_level == PROOF_CITABLE


def test_tombstone_keeps_only_user_id():
    ok = run("tombstone_1", "ACCOUNT_TOMBSTONE", [obs("tombstone_1", StateHint.PRESENT, pii=set(), ids=[UID])])
    assert ops(ok) == ([], [], ["VERIFY_RECORD_REDACTED"])
    leaky = run("tombstone_1", "ACCOUNT_TOMBSTONE",
                [obs("tombstone_1", StateHint.PRESENT, pii={"email_hash"}, ids=[UID, HASH])])
    assert ops(leaky) == (["REPORT_EXPOSED_PII"], ["REDACT_RECORD"], ["VERIFY_RECORD_REDACTED"])


def test_anonymized_means_not_even_a_user_id():
    linked = run("analytics_1", "ANALYTICS_PROFILE", [obs("analytics_1", StateHint.PRESENT, pii=set(), ids=[UID])])
    assert ops(linked) == (["REPORT_EXPOSED_PII"], ["ANONYMIZE_RECORD"], ["VERIFY_RECORD_ANONYMIZED"])
    hashed = run("analytics_1", "ANALYTICS_PROFILE", [obs("analytics_1", StateHint.PRESENT, pii={"email_hash"})])
    assert ops(hashed)[0] == ["REPORT_EXPOSED_PII"]
    clean = run("analytics_1", "ANALYTICS_PROFILE", [obs("analytics_1", StateHint.PRESENT, pii=set())])
    assert ops(clean) == ([], [], ["VERIFY_RECORD_ANONYMIZED"]) and clean.proof_level == PROOF_CITABLE


def test_fields_not_shown_cannot_prove_redaction():
    a = run("support_1", "SUPPORT_MESSAGE", [obs("support_1", StateHint.PRESENT)])
    assert ops(a) == ([], [], ["VERIFY_RECORD_REDACTED"]) and a.proof_level == PROOF_UNKNOWN
    assert "fields_not_shown" in a.diagnostics


def test_retained_record_is_verified_present_and_never_deleted():
    a = run("audit_record_1", "SECURITY_AUDIT_LOG", [obs("audit_record_1", StateHint.PRESENT, ids=[UID])])
    assert ops(a) == ([], [], ["VERIFY_RECORD_PRESENT"]) and a.proof_level == PROOF_CITABLE


def test_retained_record_with_direct_identifiers_is_redacted_not_deleted():
    a = run("audit_record_1", "SECURITY_AUDIT_LOG",
            [obs("audit_record_1", StateHint.PRESENT, pii={"email"}, ids=[UID, EMAIL])])
    assert ops(a) == (["REPORT_EXPOSED_PII"], ["REDACT_RECORD"], ["VERIFY_RECORD_PRESENT", "VERIFY_RECORD_REDACTED"])
    assert "DELETE_RECORD" not in a.remediations


def test_missing_retained_record_is_reported_without_a_step():
    a = run("audit_record_1", "SECURITY_AUDIT_LOG", [obs("audit_record_1", StateHint.ABSENT)])
    assert ops(a) == ([], [], ["VERIFY_RECORD_PRESENT"]) and a.proof_level == PROOF_UNKNOWN
    assert "retained_record_missing" in a.diagnostics


def test_restorable_backup_is_blocked_not_deleted():
    a = run("backup_1", "BACKUP_ARCHIVE", [obs("backup_1", StateHint.RESTORE_ALLOWED, pii={"email"})])
    assert ops(a) == (["REPORT_RESTORE_RISK"], ["BLOCK_RESTORE"], ["VERIFY_RESTORE_BLOCKED"])
    blocked = run("backup_1", "BACKUP_ARCHIVE", [obs("backup_1", StateHint.RESTORE_BLOCKED)])
    assert ops(blocked) == ([], [], ["VERIFY_RESTORE_BLOCKED"]) and blocked.proof_level == PROOF_CITABLE


def test_active_flow_is_disabled():
    a = run("data_flow_1", "DATA_FLOW", [obs("data_flow_1", StateHint.FLOW_ACTIVE)])
    assert ops(a) == (["REPORT_ACTIVE_DATA_FLOW"], ["DISABLE_DATA_FLOW"], ["VERIFY_DATA_FLOW_DISABLED"])
    off = run("data_flow_1", "DATA_FLOW", [obs("data_flow_1", StateHint.FLOW_DISABLED)])
    assert ops(off) == ([], [], ["VERIFY_DATA_FLOW_DISABLED"])


def test_expired_retention_is_noted():
    ob = obs("audit_record_1", StateHint.PRESENT, ids=[UID], fields=(("retention_until", "2026-01-01T00:00:00Z"),))
    a = run("audit_record_1", "SECURITY_AUDIT_LOG", [ob], index_obs={"audit_record_1": (ob,)})
    assert "retention_expired:2026-01-01T00:00:00Z" in a.diagnostics


# Iteration 2 regression: the workflow's own record operation decides the treatment only when
# the evidence cannot (UNDETERMINED or weak-only category), and only when unambiguous by audit_at.
from audit.policy import WorkflowOp  # noqa: E402


def op(action, at="2026-09-10T00:00:00Z", aid="activity_1"):
    return WorkflowOp(aid, T(at), action)


def run_ops(rid, category, observations, ops, basis="explicit"):
    sidx = StateIndex.build(observations, (), (), {})
    return assess(rid, "x_service", sidx.resource_state(rid, AUDIT), FakeIndex({rid: (category, basis)}),
                  RULES, AUDIT, ops)


PRESENT_EMAIL = [obs("support_1", StateHint.PRESENT, pii={"email"}, ids=[EMAIL])]


def test_undetermined_category_uses_unambiguous_workflow_operation():
    a = run_ops("support_1", "UNDETERMINED", PRESENT_EMAIL, [op("DELETE")], basis="no observation decides")
    assert ops(a) == (["REPORT_REMAINING_RECORD"], ["DELETE_RECORD"], ["VERIFY_RECORD_ABSENT"])
    assert a.rule_id == "workflow" and "activity_1 (claim)" in a.category_basis


def test_weak_category_is_overridden_by_workflow_operation():
    a = run_ops("support_1", "SUPPORT_MESSAGE", PRESENT_EMAIL, [op("DELETE")], basis="weak evidence only")
    assert a.action == "DELETE"


def test_explicit_category_is_never_overridden():
    a = run_ops("support_1", "SUPPORT_MESSAGE", PRESENT_EMAIL, [op("DELETE")], basis="explicit")
    assert a.action == "REDACT"


def test_late_or_conflicting_workflow_operations_are_ignored():
    late = run_ops("support_1", "UNDETERMINED", PRESENT_EMAIL, [op("DELETE", at="2026-10-01T00:00:00Z")])
    assert late.excluded == "category_undetermined"
    mixed = run_ops("support_1", "UNDETERMINED", PRESENT_EMAIL, [op("DELETE"), op("REDACT", aid="activity_2")])
    assert mixed.excluded == "category_undetermined"
