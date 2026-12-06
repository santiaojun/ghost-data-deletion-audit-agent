import dataclasses

import pytest

from audit.status import (
    COMPLETE,
    DIAG_COMPLETE_WITH_UNVERIFIED,
    DIAG_NO_ATTRIBUTABLE,
    INCOMPLETE,
    MODE_DEFAULT,
    MODE_STRICT,
    NOT_APPLICABLE,
    PROOF_CITABLE,
    PROOF_UNCITABLE,
    PROOF_UNKNOWN,
    ResourceAssessment,
    StrictModeError,
    count_diagnostic,
    decide_status,
    enforce_mode,
)


def R(rid, finding=False, proof=PROOF_CITABLE, system="account_service"):
    return ResourceAssessment(system, rid, finding, proof)


def test_not_authorized_is_not_applicable_even_with_findings():
    d = decide_status("c", False, [R("a", finding=True)])
    assert d.status == NOT_APPLICABLE and d.diagnostics == ()


def test_grounded_finding_makes_incomplete():
    d = decide_status("c", True, [R("a"), R("b", finding=True)])
    assert d.status == INCOMPLETE


def test_incomplete_tolerates_unverified_resources():
    # case_09 shape: finding on the backup, other kept resources only uncitable.
    d = decide_status("c", True, [R("backup", finding=True), R("acct", proof=PROOF_UNCITABLE), R("audit", proof=PROOF_UNKNOWN)])
    assert d.status == INCOMPLETE and d.diagnostics == ()


def test_all_citable_and_compliant_is_complete():
    d = decide_status("c", True, [R("a"), R("b")])
    assert d.status == COMPLETE and d.diagnostics == () and d.unverified == ()


def test_zero_kept_resources_is_complete_with_diagnostic():
    d = decide_status("c", True, [])
    assert d.status == COMPLETE and d.diagnostics == (DIAG_NO_ATTRIBUTABLE,)


@pytest.mark.parametrize("proof", [PROOF_UNCITABLE, PROOF_UNKNOWN])
def test_unverified_without_finding_is_complete_with_unverified(proof):
    d = decide_status("c", True, [R("a"), R("b", proof=proof)])
    assert d.status == COMPLETE
    assert d.diagnostics == (DIAG_COMPLETE_WITH_UNVERIFIED,)
    assert d.unverified == (("account_service", "b"),)


def test_finding_requires_citable_proof():
    with pytest.raises(ValueError):
        R("a", finding=True, proof=PROOF_UNCITABLE)
    with pytest.raises(ValueError):
        R("a", proof="maybe")


def test_strict_mode_fails_and_lists_cases_sorted():
    decisions = [
        decide_status("case_9", True, [R("a", proof=PROOF_UNKNOWN)]),
        decide_status("case_10", True, [R("a")]),
        decide_status("case_2", True, [R("a", proof=PROOF_UNCITABLE)]),
    ]
    with pytest.raises(StrictModeError) as exc:
        enforce_mode(decisions, MODE_STRICT)
    assert exc.value.case_ids == ("case_2", "case_9")
    assert "case_2, case_9" in str(exc.value)


def test_default_mode_passes_and_counts():
    decisions = [decide_status("x", True, [R("a", proof=PROOF_UNKNOWN)]), decide_status("y", True, [])]
    assert enforce_mode(decisions, MODE_DEFAULT) == tuple(decisions)
    assert count_diagnostic(decisions, DIAG_COMPLETE_WITH_UNVERIFIED) == 1
    assert count_diagnostic(decisions, DIAG_NO_ATTRIBUTABLE) == 1


def test_strict_mode_ok_without_unverified():
    decisions = [decide_status("x", True, []), decide_status("y", True, [R("a", finding=True)])]
    assert enforce_mode(decisions, MODE_STRICT) == tuple(decisions)


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        enforce_mode([], "lenient")


def test_decision_is_deterministic_and_frozen():
    a = decide_status("c", True, [R("b", proof=PROOF_UNKNOWN), R("a", proof=PROOF_UNKNOWN)])
    b = decide_status("c", True, [R("a", proof=PROOF_UNKNOWN), R("b", proof=PROOF_UNKNOWN)])
    assert a == b and a.unverified == (("account_service", "a"), ("account_service", "b"))
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.status = INCOMPLETE  # type: ignore[misc]
