"""Step planner: policy assessments -> ordered steps_json (Prompt 7, plan 4.6 / 11.7).

Pure function of its inputs. Steps per status:

* NOT_APPLICABLE: [].
* INCOMPLETE: for each kept resource with a grounded finding, the finding
  (cites the state evidence), its remediation and the verification of the
  required end state (both with evidence_id ""); every other kept resource,
  compliant, retained, UNKNOWN or uncitable, gets its verification step with
  evidence_id "" (future check only, no remediation).
* COMPLETE: one verification step per kept resource whose required state is
  proven by a citable observation; resources without such proof get no
  step (``COMPLETE_WITH_UNVERIFIED`` in diagnostics).

Order: ``audit.ordering.step_sort_key`` (phase, official operation rank,
system_id, resource_id), then step_no 1..n. The official order already runs
DISABLE_DATA_FLOW and BLOCK_RESTORE before record changes. Where a lineage
edge says a downstream copy should be processed before its source record
but the official order puts the source first, the planner keeps the
official order and records ``dependency_order_contradiction``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from audit.evidence.model import LineageEdge
from audit.ordering import OPERATIONS, step_sort_key
from audit.policy import Assessment
from audit.status import COMPLETE, INCOMPLETE, NOT_APPLICABLE, StatusDecision

RECORD_REMEDIATIONS = frozenset({"DELETE_RECORD", "REDACT_RECORD", "ANONYMIZE_RECORD"})


@dataclass(frozen=True)
class Plan:
    steps: tuple[dict, ...]
    diagnostics: tuple[str, ...]


def _step(phase_op: str, system_id: str, resource_id: str, evidence_id: str) -> dict:
    phase, state = OPERATIONS[phase_op]
    return {"step_no": 0, "phase": phase, "system_id": system_id, "resource_id": resource_id,
            "operation": phase_op, "state": state, "evidence_id": evidence_id}


def plan_steps(decision: StatusDecision, assessments: Sequence[Assessment],
               lineage: Iterable[LineageEdge] = ()) -> Plan:
    if decision.status == NOT_APPLICABLE:
        return Plan((), ())
    kept = [a for a in assessments if not a.excluded]
    raw: list[dict] = []
    if decision.status == INCOMPLETE:
        for a in kept:
            for f in a.findings:
                raw.append(_step(f.operation, a.system_id, a.resource_id, f.proof.source_id))
            for op in a.remediations:
                raw.append(_step(op, a.system_id, a.resource_id, ""))
            for v in a.verifications:
                raw.append(_step(v.operation, a.system_id, a.resource_id, ""))
    elif decision.status == COMPLETE:
        for a in kept:
            for v in a.verifications:
                if v.proof is not None:
                    raw.append(_step(v.operation, a.system_id, a.resource_id, v.proof.source_id))
    else:
        raise ValueError(f"unknown status {decision.status!r}")

    unique: dict[tuple, dict] = {}
    for s in sorted(raw, key=lambda s: (step_sort_key(s), s["evidence_id"])):
        unique.setdefault((s["phase"], s["operation"], s["system_id"], s["resource_id"]), s)
    steps = sorted(unique.values(), key=step_sort_key)
    for i, s in enumerate(steps, start=1):
        s["step_no"] = i
    return Plan(tuple(steps), tuple(dependency_contradictions(steps, lineage)))


def dependency_contradictions(steps: Sequence[dict], lineage: Iterable[LineageEdge]) -> list[str]:
    """Downstream copies should be changed before their source; report where the official order disagrees."""
    position = {(s["resource_id"]): s["step_no"] for s in steps if s["operation"] in RECORD_REMEDIATIONS}
    out = set()
    for e in lineage:
        if e.kind != "source_resource_id":
            continue  # flow / restore edges are handled by DISABLE / BLOCK ranking first
        up, down = position.get(e.upstream), position.get(e.downstream)
        if up is not None and down is not None and up < down:
            out.add(f"dependency_order_contradiction:{e.upstream} (step {up}) before downstream "
                    f"{e.downstream} (step {down}) [{e.source_id}]")
    return sorted(out)
