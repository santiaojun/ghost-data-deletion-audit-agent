"""Shape invariants for one output row (status + steps_json array).

* NOT_APPLICABLE: steps must be [].
* COMPLETE: only VERIFICATION steps, each citing evidence. The array may be
  empty (deletion case with no attributable resources, approved 2026-10-24).
* INCOMPLETE: at least one FINDING; findings cite evidence; remediation and
  verification steps use an empty evidence_id.
* Every step has exactly the seven contract fields, an allowed
  phase/operation/state triple, consecutive step_no from 1, official order,
  and no duplicate (phase, operation, system_id, resource_id).

``check_plan`` adds the invariants that need case context: citations exist
and were citable at audit_at; steps only touch kept resources; each finding
has its remediation and each remediation its verification; no resource gets
two different record changes; RETAIN records are never deleted; in an
INCOMPLETE row every kept resource has a verification step.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Sequence

from audit.ordering import OPERATIONS, OrderingError, step_sort_key
from audit.status import COMPLETE, INCOMPLETE, NOT_APPLICABLE
from audit.timeutil import is_visible

STEP_FIELDS = frozenset({"step_no", "phase", "system_id", "resource_id", "operation", "state", "evidence_id"})
STATUSES = (COMPLETE, INCOMPLETE, NOT_APPLICABLE)


def check_row(status: str, steps: Sequence[Any]) -> list[str]:
    """Return a list of violations (empty when the row is valid)."""
    errors: list[str] = []
    if status not in STATUSES:
        return [f"unknown deletion_status {status!r}"]
    if not isinstance(steps, (list, tuple)):
        return ["steps_json is not a JSON array"]
    if status == NOT_APPLICABLE:
        return [] if not steps else ["NOT_APPLICABLE must have an empty steps array"]

    for i, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            errors.append(f"step {i}: not an object")
            continue
        keys = set(step)
        if keys != STEP_FIELDS:
            errors.append(f"step {i}: fields {sorted(keys)} != {sorted(STEP_FIELDS)}")
            continue
        if step["step_no"] != i:
            errors.append(f"step {i}: step_no={step['step_no']!r}, expected {i}")
        op = step["operation"]
        if op not in OPERATIONS:
            errors.append(f"step {i}: unknown operation {op!r}")
            continue
        phase, state = OPERATIONS[op]
        if step["phase"] != phase or step["state"] != state:
            errors.append(f"step {i}: {op} requires phase={phase}, state={state}")
        if not isinstance(step["evidence_id"], str):
            errors.append(f"step {i}: evidence_id must be a string")
        elif status == COMPLETE and not step["evidence_id"]:
            errors.append(f"step {i}: COMPLETE steps must cite evidence")
        elif status == INCOMPLETE and phase == "FINDING" and not step["evidence_id"]:
            errors.append(f"step {i}: findings must cite evidence")
        elif status == INCOMPLETE and phase != "FINDING" and step["evidence_id"]:
            errors.append(f"step {i}: {phase} steps of an INCOMPLETE case use an empty evidence_id")
    if errors:
        return errors

    phases = [s["phase"] for s in steps]
    if status == COMPLETE and any(p != "VERIFICATION" for p in phases):
        errors.append("COMPLETE may contain only VERIFICATION steps")
    if status == INCOMPLETE and "FINDING" not in phases:
        errors.append("INCOMPLETE must contain at least one FINDING")
    try:
        if list(steps) != sorted(steps, key=step_sort_key):
            errors.append("steps are not in the official order")
    except OrderingError as exc:
        errors.append(str(exc))
    keys = [(s["phase"], s["operation"], s["system_id"], s["resource_id"]) for s in steps]
    if len(keys) != len(set(keys)):
        errors.append("duplicate step for the same (phase, operation, system_id, resource_id)")
    return errors


# --------------------------------------------------------------------------
# Plan-level invariants (Prompt 7): need the case's evidence context
# --------------------------------------------------------------------------

FINDING_REMEDIATION = {
    "REPORT_REMAINING_RECORD": frozenset({"DELETE_RECORD"}),
    "REPORT_EXPOSED_PII": frozenset({"REDACT_RECORD", "ANONYMIZE_RECORD"}),
    "REPORT_ACTIVE_DATA_FLOW": frozenset({"DISABLE_DATA_FLOW"}),
    "REPORT_RESTORE_RISK": frozenset({"BLOCK_RESTORE"}),
}
REMEDIATION_VERIFICATION = {
    "DELETE_RECORD": "VERIFY_RECORD_ABSENT",
    "REDACT_RECORD": "VERIFY_RECORD_REDACTED",
    "ANONYMIZE_RECORD": "VERIFY_RECORD_ANONYMIZED",
    "DISABLE_DATA_FLOW": "VERIFY_DATA_FLOW_DISABLED",
    "BLOCK_RESTORE": "VERIFY_RESTORE_BLOCKED",
}
RECORD_CHANGES = frozenset({"DELETE_RECORD", "REDACT_RECORD", "ANONYMIZE_RECORD"})


@dataclass(frozen=True)
class PlanContext:
    """What the plan-level invariants need to know about one case."""

    audit_at: datetime
    citable_times: Mapping[str, datetime]  # every participant id -> time it became citable
    kept: frozenset[str]  # kept resource ids
    retained: frozenset[str]  # kept resources whose policy is RETAIN


def check_plan(status: str, steps: Sequence[Any], ctx: PlanContext) -> list[str]:
    """Plan invariants beyond row shape. Call after ``check_row`` passes."""
    errors: list[str] = []
    if status == NOT_APPLICABLE:
        return errors
    by_resource: dict[str, set[str]] = {}
    for s in steps:
        by_resource.setdefault(s["resource_id"], set()).add(s["operation"])
        ev = s["evidence_id"]
        if ev:
            when = ctx.citable_times.get(ev)
            if when is None:
                errors.append(f"citation {ev!r} is not a participant file_id, activity_id or audit_id")
            elif not is_visible(when, ctx.audit_at):
                errors.append(f"citation {ev!r} is captured after audit_at")
        if s["resource_id"] not in ctx.kept:
            errors.append(f"step on {s['resource_id']} which is not a kept resource")
    for rid, ops in sorted(by_resource.items()):
        for finding, fixes in FINDING_REMEDIATION.items():
            if finding in ops and not ops & fixes:
                errors.append(f"{rid}: {finding} without a remediation")
        for fix, verify in REMEDIATION_VERIFICATION.items():
            if fix in ops and verify not in ops:
                errors.append(f"{rid}: {fix} without {verify}")
        if len(ops & RECORD_CHANGES) > 1:
            errors.append(f"{rid}: conflicting remediations {sorted(ops & RECORD_CHANGES)}")
        if rid in ctx.retained and "DELETE_RECORD" in ops:
            errors.append(f"{rid}: DELETE_RECORD on a record that policy retains")
    if status == INCOMPLETE:
        for rid in sorted(ctx.kept - set(by_resource)):
            errors.append(f"{rid}: kept resource without a verification step")
        for rid, ops in sorted(by_resource.items()):
            if not any(OPERATIONS[o][0] == "VERIFICATION" for o in ops):
                errors.append(f"{rid}: no verification step")
    return errors
