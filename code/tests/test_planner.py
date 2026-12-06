"""Planner (Prompt 7): status-specific step sets, citations, ordering, dependency notes."""

from __future__ import annotations

from audit.evidence.model import LineageEdge, SourceKind
from audit.invariants import PlanContext, check_plan, check_row
from audit.planner import plan_steps
from audit.policy import Assessment, Finding, Verification
from audit.state import Axis, RecordState, StateObs
from audit.status import PROOF_CITABLE, PROOF_UNCITABLE, PROOF_UNKNOWN, decide_status
from audit.timeutil import parse_ts

T = parse_ts
AUDIT = T("2026-09-30T12:00:00Z")


def proof(source):
    return StateObs("r", Axis.RECORD, "primary", RecordState.PRESENT, T("2026-09-01T00:00:00Z"),
                    T("2026-09-01T00:00:00Z"), source, SourceKind.LOG, "l", True)


def A(rid, system, findings=(), remediations=(), verifications=(), level=PROOF_CITABLE, action="DELETE"):
    return Assessment(rid, system, "C", "explicit", "rule", action, "S",
                      tuple(Finding(op, proof(ev)) for op, ev in findings), tuple(remediations),
                      tuple(Verification(op, proof(ev) if ev else None) for op, ev in verifications), level)


def plan(assessments, lineage=()):
    decision = decide_status("case_x", True, [a.status_input() for a in assessments])
    return decision, plan_steps(decision, assessments, lineage)


def ctx(assessments, retained=()):
    times = {f"evidence_{i}": T("2026-09-01T00:00:00Z") for i in range(1, 10)}
    return PlanContext(AUDIT, times, frozenset(a.resource_id for a in assessments), frozenset(retained))


CASE = [
    A("search_1", "search_service", [("REPORT_REMAINING_RECORD", "evidence_2")], ["DELETE_RECORD"],
      [("VERIFY_RECORD_ABSENT", "")]),
    A("data_flow_1", "integration_service", [("REPORT_ACTIVE_DATA_FLOW", "evidence_3")], ["DISABLE_DATA_FLOW"],
      [("VERIFY_DATA_FLOW_DISABLED", "")], action="DISABLE_FLOW"),
    A("account_1", "account_service", verifications=[("VERIFY_RECORD_ABSENT", "evidence_1")]),
    A("audit_record_1", "security_service", verifications=[("VERIFY_RECORD_PRESENT", "")], level=PROOF_UNKNOWN,
      action="RETAIN"),
]


def test_incomplete_plan_shape_and_order():
    decision, p = plan(CASE)
    assert decision.status == "INCOMPLETE"
    got = [(s["step_no"], s["operation"], s["resource_id"], s["evidence_id"]) for s in p.steps]
    assert got == [
        (1, "REPORT_REMAINING_RECORD", "search_1", "evidence_2"),
        (2, "REPORT_ACTIVE_DATA_FLOW", "data_flow_1", "evidence_3"),
        (3, "DISABLE_DATA_FLOW", "data_flow_1", ""),
        (4, "DELETE_RECORD", "search_1", ""),
        (5, "VERIFY_RECORD_ABSENT", "account_1", ""),  # already compliant: future check, no citation
        (6, "VERIFY_RECORD_ABSENT", "search_1", ""),
        (7, "VERIFY_RECORD_PRESENT", "audit_record_1", ""),  # UNKNOWN state: verification only
        (8, "VERIFY_DATA_FLOW_DISABLED", "data_flow_1", ""),
    ]
    assert check_row("INCOMPLETE", list(p.steps)) == []
    assert check_plan("INCOMPLETE", p.steps, ctx(CASE, ["audit_record_1"])) == []


def test_complete_cites_proofs_and_skips_unverified():
    case = [A("account_1", "account_service", verifications=[("VERIFY_RECORD_ABSENT", "evidence_1")]),
            A("audit_record_1", "security_service", verifications=[("VERIFY_RECORD_PRESENT", "")],
              level=PROOF_UNCITABLE, action="RETAIN")]
    decision, p = plan(case)
    assert decision.status == "COMPLETE" and decision.unverified == (("security_service", "audit_record_1"),)
    assert [(s["operation"], s["evidence_id"]) for s in p.steps] == [("VERIFY_RECORD_ABSENT", "evidence_1")]
    assert check_row("COMPLETE", list(p.steps)) == []


def test_zero_kept_resources_is_complete_empty():
    decision, p = plan([])
    assert decision.status == "COMPLETE" and p.steps == () and "no_attributable_resources" in decision.diagnostics


def test_not_applicable_is_empty():
    decision = decide_status("case_x", False, [a.status_input() for a in CASE])
    assert plan_steps(decision, CASE).steps == ()


def test_input_order_does_not_change_the_plan():
    _, a = plan(CASE)
    _, b = plan(list(reversed(CASE)))
    assert a.steps == b.steps


def test_dependency_contradiction_is_logged_not_reordered():
    case = [A("account_1", "account_service", [("REPORT_REMAINING_RECORD", "evidence_1")], ["DELETE_RECORD"],
              [("VERIFY_RECORD_ABSENT", "")]),
            A("search_1", "search_service", [("REPORT_REMAINING_RECORD", "evidence_2")], ["DELETE_RECORD"],
              [("VERIFY_RECORD_ABSENT", "")])]
    edge = LineageEdge("account_1", "search_1", "source_resource_id", "evidence_2", T("2026-09-01T00:00:00Z"), "row")
    _, p = plan(case, [edge])
    deletes = [s["resource_id"] for s in p.steps if s["operation"] == "DELETE_RECORD"]
    assert deletes == ["account_1", "search_1"]  # official order kept
    assert len(p.diagnostics) == 1 and p.diagnostics[0].startswith("dependency_order_contradiction:account_1")
