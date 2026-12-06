import csv
import json

import pytest

from audit.invariants import check_row
from conftest import REAL_DATASET


def S(no, phase, op, state, rid="r1", system="account_service", ev=""):
    return {"step_no": no, "phase": phase, "system_id": system, "resource_id": rid,
            "operation": op, "state": state, "evidence_id": ev}


def test_complete_may_be_empty():
    assert check_row("COMPLETE", []) == []


def test_not_applicable_must_be_empty():
    assert check_row("NOT_APPLICABLE", []) == []
    assert check_row("NOT_APPLICABLE", [S(1, "VERIFICATION", "VERIFY_RECORD_ABSENT", "ABSENT", ev="e")])


def test_complete_requires_cited_verification_only():
    assert check_row("COMPLETE", [S(1, "VERIFICATION", "VERIFY_RECORD_ABSENT", "ABSENT", ev="evidence_1")]) == []
    assert any("cite" in e for e in check_row("COMPLETE", [S(1, "VERIFICATION", "VERIFY_RECORD_ABSENT", "ABSENT")]))
    bad = [S(1, "FINDING", "REPORT_REMAINING_RECORD", "PRESENT", ev="e")]
    assert any("only VERIFICATION" in e for e in check_row("COMPLETE", bad))


def test_incomplete_requires_grounded_finding():
    no_finding = [S(1, "REMEDIATION", "DELETE_RECORD", "ABSENT"), S(2, "VERIFICATION", "VERIFY_RECORD_ABSENT", "ABSENT")]
    assert any("at least one FINDING" in e for e in check_row("INCOMPLETE", no_finding))
    uncited = [S(1, "FINDING", "REPORT_REMAINING_RECORD", "PRESENT")]
    assert any("findings must cite" in e for e in check_row("INCOMPLETE", uncited))


def test_incomplete_future_steps_have_empty_evidence():
    steps = [S(1, "FINDING", "REPORT_REMAINING_RECORD", "PRESENT", ev="e"), S(2, "REMEDIATION", "DELETE_RECORD", "ABSENT", ev="e")]
    assert any("empty evidence_id" in e for e in check_row("INCOMPLETE", steps))


def test_numbering_order_triples_and_duplicates():
    assert any("step_no" in e for e in check_row("COMPLETE", [S(2, "VERIFICATION", "VERIFY_RECORD_ABSENT", "ABSENT", ev="e")]))
    assert any("requires phase" in e for e in check_row("COMPLETE", [S(1, "VERIFICATION", "VERIFY_RECORD_ABSENT", "PRESENT", ev="e")]))
    unordered = [S(1, "VERIFICATION", "VERIFY_RECORD_PRESENT", "PRESENT", ev="e"), S(2, "VERIFICATION", "VERIFY_RECORD_ABSENT", "ABSENT", ev="e")]
    assert any("official order" in e for e in check_row("COMPLETE", unordered))
    dup = [S(1, "VERIFICATION", "VERIFY_RECORD_ABSENT", "ABSENT", ev="e"), S(2, "VERIFICATION", "VERIFY_RECORD_ABSENT", "ABSENT", ev="e")]
    assert any("duplicate" in e for e in check_row("COMPLETE", dup))
    extra = [dict(S(1, "VERIFICATION", "VERIFY_RECORD_ABSENT", "ABSENT", ev="e"), note="x")]
    assert any("fields" in e for e in check_row("COMPLETE", extra))


def test_unknown_status():
    assert check_row("PARTIAL", []) == ["unknown deletion_status 'PARTIAL'"]


@pytest.mark.skipif(not REAL_DATASET.is_dir(), reason="participant dataset not present")
def test_all_sample_answers_satisfy_invariants():
    # Contract check only: public answers validate the invariants, never predictions.
    with (REAL_DATASET / "sample_output.csv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            assert check_row(row["deletion_status"], json.loads(row["steps_json"])) == [], row["case_id"]


# ---------------------------------------------------------------------------
# One deliberately broken plan per invariant (Prompt 7)
# ---------------------------------------------------------------------------

from audit.invariants import PlanContext, check_plan  # noqa: E402
from audit.timeutil import parse_ts  # noqa: E402

F1 = S(1, "FINDING", "REPORT_REMAINING_RECORD", "PRESENT", "search_1", "search_service", "evidence_1")
R2 = S(2, "REMEDIATION", "DELETE_RECORD", "ABSENT", "search_1", "search_service")
V3 = S(3, "VERIFICATION", "VERIFY_RECORD_ABSENT", "ABSENT", "search_1", "search_service")
GOOD = [F1, R2, V3]


def renumber(steps):
    return [dict(s, step_no=i) for i, s in enumerate(steps, start=1)]


ROW_CASES = {
    "unknown_status": ("DONE", GOOD, "unknown deletion_status"),
    "not_an_array": ("INCOMPLETE", {"a": 1}, "not a JSON array"),
    "not_applicable_with_steps": ("NOT_APPLICABLE", GOOD, "empty steps array"),
    "step_not_object": ("INCOMPLETE", [F1, "x"], "not an object"),
    "wrong_fields": ("INCOMPLETE", [dict(F1, extra=1)], "fields"),
    "step_no_gap": ("INCOMPLETE", [F1, dict(R2, step_no=3)], "step_no"),
    "unknown_operation": ("INCOMPLETE", [dict(F1, operation="PURGE")], "unknown operation"),
    "phase_state_mismatch": ("INCOMPLETE", [dict(F1, state="ABSENT"), R2, V3], "requires phase"),
    "evidence_not_string": ("INCOMPLETE", [dict(F1, evidence_id=None), R2, V3], "must be a string"),
    "complete_uncited": ("COMPLETE", [dict(V3, step_no=1)], "must cite"),
    "finding_uncited": ("INCOMPLETE", [dict(F1, evidence_id=""), R2, V3], "findings must cite"),
    "future_step_cited": ("INCOMPLETE", [F1, dict(R2, evidence_id="evidence_1"), V3], "empty evidence_id"),
    "complete_with_finding": ("COMPLETE", [F1], "only VERIFICATION"),
    "incomplete_without_finding": ("INCOMPLETE", renumber([R2, V3]), "at least one FINDING"),
    "wrong_order": ("INCOMPLETE", renumber([F1, V3, R2]), "official order"),
    "duplicate_step": ("INCOMPLETE", renumber([F1, R2, V3, V3]), "duplicate"),
}


@pytest.mark.parametrize("name", sorted(ROW_CASES))
def test_row_invariant_catches_broken_plan(name):
    status, steps, needle = ROW_CASES[name]
    assert check_row("INCOMPLETE", GOOD) == []
    errors = check_row(status, steps)
    assert any(needle in e for e in errors), (name, errors)


AUDIT = parse_ts("2026-09-30T12:00:00Z")
TIMES = {"evidence_1": parse_ts("2026-09-01T00:00:00Z"), "evidence_late": parse_ts("2026-10-01T00:00:00Z")}


def pctx(kept=("search_1",), retained=()):
    return PlanContext(AUDIT, TIMES, frozenset(kept), frozenset(retained))


PLAN_CASES = {
    "citation_unknown": (renumber([dict(F1, evidence_id="evidence_404"), R2, V3]), pctx(), "not a participant"),
    "citation_after_audit_at": (renumber([dict(F1, evidence_id="evidence_late"), R2, V3]), pctx(),
                                "captured after audit_at"),
    "step_on_excluded_resource": (GOOD, pctx(kept=()), "not a kept resource"),
    "finding_without_remediation": (renumber([F1, V3]), pctx(), "without a remediation"),
    "remediation_without_verification": (renumber([F1, R2]), pctx(), "without VERIFY_RECORD_ABSENT"),
    "conflicting_remediations": (renumber([F1, R2, S(3, "REMEDIATION", "REDACT_RECORD", "REDACTED", "search_1",
                                                    "search_service"), V3]), pctx(), "conflicting remediations"),
    "retained_record_deleted": (GOOD, pctx(retained=("search_1",)), "policy retains"),
    "kept_resource_without_verification": (GOOD, pctx(kept=("search_1", "account_1")),
                                           "kept resource without a verification"),
    "resource_without_verification": (renumber([F1, R2]), pctx(), "no verification step"),
}


@pytest.mark.parametrize("name", sorted(PLAN_CASES))
def test_plan_invariant_catches_broken_plan(name):
    steps, ctx, needle = PLAN_CASES[name]
    assert check_plan("INCOMPLETE", GOOD, pctx()) == []
    errors = check_plan("INCOMPLETE", steps, ctx)
    assert any(needle in e for e in errors), (name, errors)
