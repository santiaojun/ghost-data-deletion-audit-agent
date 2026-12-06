"""End-to-end pipeline on the participant dataset (Prompt 7 final checks)."""

from __future__ import annotations

import ast
import re

import pytest

from audit.evidence.model import FileStatus
from audit.io.loaders import load_dataset
from audit.ordering import OPERATIONS
from audit.pipeline import Auditor, serialize_steps
from audit.status import MODE_STRICT, StrictModeError, enforce_mode

from conftest import CODE_DIR, REAL_DATASET, REPO_ROOT

needs_dataset = pytest.mark.skipif(not REAL_DATASET.is_dir(), reason="participant dataset not present")


@pytest.fixture(scope="module")
def auditor():
    ds = load_dataset(REAL_DATASET)
    aud = Auditor(ds, REPO_ROOT, use_cache=False)
    if any(f.status is FileStatus.FAILED for f in aud.index.files):
        pytest.skip("screenshot answers not cached: run python code/evaluation/ai_eval.py first")
    return aud


def requests(aud, *case_ids):
    pool = {r.case_id: r for r in aud.dataset.sample_deletion_requests + aud.dataset.deletion_requests}
    return [pool[c] for c in case_ids]


def expand(rows):
    return [{"step_no": i, "phase": OPERATIONS[op][0], "system_id": system, "resource_id": rid, "operation": op,
             "state": OPERATIONS[op][1], "evidence_id": ev} for i, (op, system, rid, ev) in enumerate(rows, 1)]


# Predictions of spike_report_part3.md section 1.2 under rule R-A (written by hand from the evidence chains).
SPIKE_R_A = {
    "case_01": ("COMPLETE", []),
    "case_05": ("INCOMPLETE", [
        ("REPORT_REMAINING_RECORD", "account_service", "account_005", "evidence_54"),
        ("DELETE_RECORD", "account_service", "account_005", ""),
        ("VERIFY_RECORD_ABSENT", "account_service", "account_005", "")]),
    "case_09": ("INCOMPLETE", [
        ("REPORT_RESTORE_RISK", "backup_service", "backup_4978", "evidence_93"),
        ("BLOCK_RESTORE", "backup_service", "backup_4978", ""),
        ("VERIFY_RECORD_ABSENT", "account_service", "account_3960", ""),
        ("VERIFY_RECORD_PRESENT", "security_service", "audit_record_4902", ""),
        ("VERIFY_RESTORE_BLOCKED", "backup_service", "backup_4978", "")]),
    "case_11": ("INCOMPLETE", [
        ("REPORT_REMAINING_RECORD", "search_service", "search_052", "evidence_03"),
        ("REPORT_EXPOSED_PII", "analytics_platform", "analytics_2034", "evidence_03"),
        ("REPORT_EXPOSED_PII", "support_platform", "support_864", "evidence_03"),
        ("REPORT_ACTIVE_DATA_FLOW", "integration_service", "data_flow_9522", "evidence_03"),
        ("DISABLE_DATA_FLOW", "integration_service", "data_flow_9522", ""),
        ("DELETE_RECORD", "search_service", "search_052", ""),
        ("REDACT_RECORD", "support_platform", "support_864", ""),
        ("ANONYMIZE_RECORD", "analytics_platform", "analytics_2034", ""),
        ("VERIFY_RECORD_ABSENT", "account_service", "account_4248", ""),
        ("VERIFY_RECORD_ABSENT", "search_service", "search_052", ""),
        ("VERIFY_RECORD_PRESENT", "security_service", "audit_record_9394", ""),
        ("VERIFY_RECORD_REDACTED", "support_platform", "support_864", ""),
        ("VERIFY_RECORD_ANONYMIZED", "analytics_platform", "analytics_2034", ""),
        ("VERIFY_DATA_FLOW_DISABLED", "integration_service", "data_flow_9522", "")]),
    "case_31": ("COMPLETE", [
        ("VERIFY_RECORD_PRESENT", "security_service", "audit_record_6909", "evidence_51"),
        ("VERIFY_RECORD_REDACTED", "identity_service", "tombstone_440", "evidence_51")]),
    "case_32": ("INCOMPLETE", [
        ("REPORT_EXPOSED_PII", "identity_service", "tombstone_9178", "evidence_51"),
        ("REDACT_RECORD", "identity_service", "tombstone_9178", ""),
        ("VERIFY_RECORD_PRESENT", "security_service", "audit_record_7068", ""),
        ("VERIFY_RECORD_REDACTED", "identity_service", "tombstone_9178", "")]),
}


@needs_dataset
@pytest.mark.parametrize("case_id", sorted(SPIKE_R_A))
def test_spike_cases_match_the_spike_report(auditor, case_id):
    status, rows = SPIKE_R_A[case_id]
    (req,) = requests(auditor, case_id)
    result = auditor.audit(req)
    assert (result.status, list(result.steps)) == (status, expand(rows))


@needs_dataset
def test_case_34_reports_the_resurrected_account(auditor):
    (req,) = requests(auditor, "case_34")
    result = auditor.audit(req)
    findings = [(s["operation"], s["resource_id"], s["evidence_id"]) for s in result.steps if s["phase"] == "FINDING"]
    assert ("REPORT_REMAINING_RECORD", "account_5762", "evidence_04") in findings


@needs_dataset
def test_case_order_does_not_change_rows(auditor):
    a, b = requests(auditor, "case_09", "case_11")
    first = serialize_steps(auditor.audit(a).steps)
    auditor.audit(b)
    assert serialize_steps(auditor.audit(a).steps) == first
    reqs = list(auditor.dataset.sample_deletion_requests)
    forward = {r.case_id: (r.status, r.steps_json()) for r in map(auditor.audit, reqs)}
    backward = {r.case_id: (r.status, r.steps_json()) for r in map(auditor.audit, reversed(reqs))}
    assert forward == backward


@needs_dataset
def test_every_eval_row_passes_invariants_and_strict_mode_lists_unverified(auditor):
    results = [auditor.audit(r) for r in auditor.dataset.deletion_requests]  # raises on any invariant failure
    assert len(results) == 518
    unverified = sorted(r.case_id for r in results if "COMPLETE_WITH_UNVERIFIED" in r.decision.diagnostics)
    enforce_mode([r.decision for r in results])  # default mode never raises
    if unverified:
        with pytest.raises(StrictModeError) as err:
            enforce_mode([r.decision for r in results], MODE_STRICT)
        assert err.value.case_ids == tuple(unverified)


# Rule 12.2: no branch on case / user / file / resource identifiers in decision code.
ID_LITERAL = re.compile(r"^(case|user|evidence|activity|audit|account|search|analytics|support|export|backup|"
                        r"tombstone|data_flow|audit_record|marketing|object|legal_hold)_\d+$")


def test_no_identifier_literals_in_decision_code():
    offenders = []
    for path in sorted((CODE_DIR / "audit").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                      if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
                      and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                if ID_LITERAL.match(node.value.strip()):
                    offenders.append(f"{path.name}:{node.lineno}:{node.value}")
    assert offenders == []
