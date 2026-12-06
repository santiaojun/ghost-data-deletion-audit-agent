"""Policy application per kept resource (Prompt 7, plan 4.5 / 11.6).

For every kept resource:

1. Category: the evidence index's per-resource category, with the basis
   recorded (explicit, overrides weak evidence, or ``[weak]`` only). An
   UNDETERMINED or CONFLICTED category is never defaulted to DELETE: the
   resource is excluded and reported (``category_undetermined``). Exception
   (iteration 2): when the category is UNDETERMINED or weak-only and the
   deletion workflow applied exactly one record operation to the resource
   by audit_at, that operation's treatment is used (basis recorded).
2. Rule: the ``deletion_rules.csv`` row for that category. DATA_FLOW is not a
   data category; an active flow must be disabled.
3. Required end state and the comparison with the reconstructed state:

   | action | target | violation (finding -> remediation) |
   |---|---|---|
   | DELETE | ABSENT | any present-like copy -> REPORT_REMAINING_RECORD -> DELETE_RECORD |
   | REDACT | REDACTED: only the stable user_id | name/email/phone/hash shown -> REPORT_EXPOSED_PII -> REDACT_RECORD |
   | ANONYMIZE | ANONYMIZED: no identifier, hash or user_id | any identifier incl. user_id -> REPORT_EXPOSED_PII -> ANONYMIZE_RECORD |
   | RETAIN (records) | present, only the stable user_id | direct identifiers shown -> REPORT_EXPOSED_PII -> REDACT_RECORD |
   | RETAIN (backup archive) | restore BLOCKED | restorable -> REPORT_RESTORE_RISK -> BLOCK_RESTORE |
   | (data flow) | DISABLED | active -> REPORT_ACTIVE_DATA_FLOW -> DISABLE_DATA_FLOW |

   RETAIN categories are never deleted. A retained record always gets
   VERIFY_RECORD_PRESENT; when it also needs redaction it additionally gets
   VERIFY_RECORD_REDACTED.
4. Proof: a finding cites the citable observation that shows the violation;
   a compliant resource's verification cites the citable observation of its
   final state. A state that is known only from uncitable records, UNKNOWN,
   CONFLICTED, or present without its fields shown (for REDACT / ANONYMIZE /
   identifier checks) yields no finding and no cited proof.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Mapping, Sequence

from audit.evidence.index import CONFLICTED as CATEGORY_CONFLICTED
from audit.evidence.index import EvidenceIndex
from audit.evidence.model import DATA_FLOW, UNDETERMINED
from audit.gates import is_record_usable
from audit.io.loaders import DeletionRule
from audit.state import (
    DIRECT_IDENTIFIERS,
    UNSPECIFIED,
    AxisState,
    FlowState,
    RecordState,
    ResourceState,
    RestoreState,
    StateObs,
)
from audit.status import PROOF_CITABLE, PROOF_UNCITABLE, PROOF_UNKNOWN, ResourceAssessment
from audit.timeutil import parse_ts

DELETE, REDACT, ANONYMIZE, RETAIN = "DELETE", "REDACT", "ANONYMIZE", "RETAIN"
DISABLE_FLOW = "DISABLE_FLOW"  # pseudo-action for DATA_FLOW resources
BACKUP_ARCHIVE = "BACKUP_ARCHIVE"

# Verification operation proving each required end state.
VERIFY_FOR_ACTION = MappingProxyType({
    DELETE: "VERIFY_RECORD_ABSENT", REDACT: "VERIFY_RECORD_REDACTED", ANONYMIZE: "VERIFY_RECORD_ANONYMIZED",
    RETAIN: "VERIFY_RECORD_PRESENT", DISABLE_FLOW: "VERIFY_DATA_FLOW_DISABLED",
})
VERIFY_RESTORE = "VERIFY_RESTORE_BLOCKED"
_PRESENT_LIKE = (RecordState.PRESENT, RecordState.REDACTED, RecordState.ANONYMIZED)


class PolicyError(ValueError):
    pass


@dataclass(frozen=True)
class RuleRef:
    rule_id: str
    category: str
    condition: str
    action: str


def rules_by_category(rules: Sequence[DeletionRule]) -> Mapping[str, RuleRef]:
    out: dict[str, RuleRef] = {}
    for r in rules:
        if r.data_category in out:
            raise PolicyError(f"two rules for category {r.data_category}: {out[r.data_category].rule_id}, {r.rule_id}")
        out[r.data_category] = RuleRef(r.rule_id, r.data_category, r.condition, r.required_action)
    return MappingProxyType(out)


@dataclass(frozen=True)
class Finding:
    operation: str
    proof: StateObs  # citable observation showing the violation


@dataclass(frozen=True)
class Verification:
    operation: str
    proof: StateObs | None  # citable proof of the state already reached (COMPLETE citations)


@dataclass(frozen=True)
class Assessment:
    """Policy outcome for one kept resource. ``excluded`` resources produce no step."""

    resource_id: str
    system_id: str
    category: str
    category_basis: str
    rule_id: str
    action: str
    state: str  # reconstructed state on the decisive axis, for diagnostics
    findings: tuple[Finding, ...] = ()
    remediations: tuple[str, ...] = ()
    verifications: tuple[Verification, ...] = ()
    proof_level: str = PROOF_UNKNOWN
    excluded: str = ""  # reason, e.g. category_undetermined
    diagnostics: tuple[str, ...] = ()

    @property
    def has_grounded_finding(self) -> bool:
        return bool(self.findings)

    def status_input(self) -> ResourceAssessment:
        return ResourceAssessment(self.system_id, self.resource_id, self.has_grounded_finding, self.proof_level)


WORKFLOW_ACTIONS = MappingProxyType({"DELETE_RECORD": DELETE, "REDACT_RECORD": REDACT, "ANONYMIZE_RECORD": ANONYMIZE})
WEAK_ONLY = "weak evidence only"


@dataclass(frozen=True)
class WorkflowOp:
    """A deletion-workflow record operation on a resource (a claim; used only to pick a treatment)."""

    activity_id: str
    time: datetime
    action: str


def workflow_ops(activity) -> Mapping[str, tuple[WorkflowOp, ...]]:
    out: dict[str, list[WorkflowOp]] = {}
    for ev in activity:
        if ev.source_system == "deletion_worker" and ev.event_type in WORKFLOW_ACTIONS:
            out.setdefault(ev.resource_id, []).append(
                WorkflowOp(ev.activity_id, ev.event_time, WORKFLOW_ACTIONS[ev.event_type]))
    return MappingProxyType({k: tuple(sorted(v, key=lambda w: (w.time, w.activity_id))) for k, v in out.items()})


def _workflow_action(ops: Sequence[WorkflowOp], audit_at: datetime) -> tuple[str, str] | None:
    """The single treatment the workflow applied to the resource by audit_at, if unambiguous."""
    visible = [w for w in ops if is_record_usable(w.time, audit_at)]
    actions = {w.action for w in visible}
    if len(actions) != 1:
        return None
    return actions.pop(), ",".join(w.activity_id for w in visible)


def assess(resource_id: str, system_id: str, state: ResourceState, index: EvidenceIndex,
           rules: Mapping[str, RuleRef], audit_at: datetime, ops: Sequence[WorkflowOp] = ()) -> Assessment:
    cat = index.category_at(resource_id, audit_at)
    base = dict(resource_id=resource_id, system_id=system_id, category=cat.category, category_basis=cat.basis)
    if (cat.category == UNDETERMINED or cat.basis == WEAK_ONLY) and cat.category != DATA_FLOW:
        # Iteration 2: evidence cannot decide the category. The deletion workflow's own record
        # operation shows the treatment the organization classified the record for; it decides the
        # action only (never the state), and only when it is unambiguous.
        chosen = _workflow_action(ops, audit_at)
        if chosen is not None and (cat.category == UNDETERMINED or rules.get(cat.category) is None
                                   or rules[cat.category].action != chosen[0]):
            action, ids = chosen
            a = Assessment(**{**base, "category_basis": f"{cat.basis}; action from workflow operation {ids} (claim)"},
                           rule_id="workflow", action=action, state="")
            if action == DELETE:
                return _delete(a, state.record, audit_at)
            return _treat(a, state.record, audit_at)
    if cat.category in (UNDETERMINED, CATEGORY_CONFLICTED):
        detail = "; ".join(f"{c}<-{b}" for c, b in cat.candidates) or cat.basis
        return Assessment(**base, rule_id="", action="", state="", excluded=f"category_{cat.category.lower()}",
                          diagnostics=(f"category {cat.category}: {detail}",))
    if cat.category == DATA_FLOW:
        return _flow(Assessment(**base, rule_id="(data flow)", action=DISABLE_FLOW, state=""), state.flow, audit_at)
    rule = rules.get(cat.category)
    if rule is None:
        return Assessment(**base, rule_id="", action="", state="", excluded="no_rule",
                          diagnostics=(f"no deletion rule for category {cat.category}",))
    a = Assessment(**base, rule_id=rule.rule_id, action=rule.action, state="")
    diags = tuple(_condition_notes(rule, resource_id, index, audit_at))
    if cat.category == BACKUP_ARCHIVE:
        return _restore(_with(a, diagnostics=diags), state.restore, audit_at)
    if rule.action == DELETE:
        return _delete(_with(a, diagnostics=diags), state.record, audit_at)
    if rule.action in (REDACT, ANONYMIZE):
        return _treat(_with(a, diagnostics=diags), state.record, audit_at)
    if rule.action == RETAIN:
        return _retain(_with(a, diagnostics=diags), state.record, audit_at)
    raise PolicyError(f"{rule.rule_id}: unknown required_action {rule.action!r}")


def _with(a: Assessment, **changes) -> Assessment:
    data = {f: getattr(a, f) for f in a.__dataclass_fields__}
    if "diagnostics" in changes:
        changes["diagnostics"] = a.diagnostics + tuple(changes["diagnostics"])
    data.update(changes)
    return Assessment(**data)


def _level(axis: AxisState, proof: StateObs | None) -> str:
    if not axis.known:
        return PROOF_UNKNOWN
    return PROOF_CITABLE if proof is not None else PROOF_UNCITABLE


def _state_diag(axis: AxisState) -> tuple[str, ...]:
    return axis.diagnostics + ((f"{axis.axis.value}_state_{axis.state.value}",) if not axis.known else ())


def _delete(a: Assessment, axis: AxisState, audit_at: datetime) -> Assessment:
    verify = VERIFY_FOR_ACTION[DELETE]
    copy = axis.deciding_copy
    if axis.state in _PRESENT_LIKE:
        proof = copy.proof(audit_at)
        if proof is not None:
            return _with(a, state=axis.state.value, findings=(Finding("REPORT_REMAINING_RECORD", proof),),
                         remediations=("DELETE_RECORD",), verifications=(Verification(verify, None),),
                         proof_level=PROOF_CITABLE, diagnostics=axis.diagnostics)
        return _with(a, state=axis.state.value, verifications=(Verification(verify, None),),
                     proof_level=PROOF_UNCITABLE, diagnostics=axis.diagnostics + ("violation_not_citable",))
    proof = copy.proof(audit_at) if axis.state is RecordState.ABSENT else None
    return _with(a, state=axis.state.value, verifications=(Verification(verify, proof),),
                 proof_level=_level(axis, proof), diagnostics=_state_diag(axis))


def _exposed(copy_exposure: frozenset[str] | None, allow_stable_ref: bool, state: RecordState) -> bool | None:
    """Whether the record still links to a person beyond what the action allows (None: fields not shown)."""
    if state is RecordState.ANONYMIZED:
        return False
    if state is RecordState.REDACTED:
        return not allow_stable_ref
    if copy_exposure is None:
        return None
    return bool(copy_exposure & (DIRECT_IDENTIFIERS | {UNSPECIFIED}))


def _treat(a: Assessment, axis: AxisState, audit_at: datetime) -> Assessment:
    """REDACT (stable user_id allowed) or ANONYMIZE (nothing may link the record)."""
    redact = a.action == REDACT
    verify = VERIFY_FOR_ACTION[a.action]
    finding_op, remediation = "REPORT_EXPOSED_PII", ("REDACT_RECORD" if redact else "ANONYMIZE_RECORD")
    copy = axis.deciding_copy
    if axis.state is RecordState.ABSENT:
        # The policy keeps this record in treated form; a missing record cannot be remediated by any
        # official operation. Report it and verify the state that was found.
        proof = copy.proof(audit_at)
        return _with(a, state=axis.state.value, verifications=(Verification("VERIFY_RECORD_ABSENT", proof),),
                     proof_level=_level(axis, proof), diagnostics=axis.diagnostics + (f"{a.action.lower()}_target_absent",))
    if axis.state not in _PRESENT_LIKE:
        return _with(a, state=axis.state.value, verifications=(Verification(verify, None),),
                     proof_level=PROOF_UNKNOWN, diagnostics=_state_diag(axis))
    exposed = _exposed(copy.exposure, redact, axis.state)
    if exposed is None:
        return _with(a, state=axis.state.value, verifications=(Verification(verify, None),),
                     proof_level=PROOF_UNKNOWN, diagnostics=axis.diagnostics + ("fields_not_shown",))
    proof = copy.proof(audit_at, informative=True)
    if exposed:
        if proof is not None:
            return _with(a, state=axis.state.value, findings=(Finding(finding_op, proof),),
                         remediations=(remediation,), verifications=(Verification(verify, None),),
                         proof_level=PROOF_CITABLE, diagnostics=axis.diagnostics)
        return _with(a, state=axis.state.value, verifications=(Verification(verify, None),),
                     proof_level=PROOF_UNCITABLE, diagnostics=axis.diagnostics + ("violation_not_citable",))
    return _with(a, state=axis.state.value, verifications=(Verification(verify, proof),),
                 proof_level=_level(axis, proof), diagnostics=axis.diagnostics)


def _retain(a: Assessment, axis: AxisState, audit_at: datetime) -> Assessment:
    present = VERIFY_FOR_ACTION[RETAIN]
    copy = axis.deciding_copy
    if axis.state not in _PRESENT_LIKE:
        note = ("retained_record_missing",) if axis.state is RecordState.ABSENT else ()
        return _with(a, state=axis.state.value, verifications=(Verification(present, None),),
                     proof_level=PROOF_UNKNOWN, diagnostics=_state_diag(axis) + note)
    proof = copy.proof(audit_at)
    exposed = _exposed(copy.exposure, True, axis.state)
    if exposed:
        shown = copy.proof(audit_at, informative=True)
        if shown is not None:
            return _with(a, state=axis.state.value, findings=(Finding("REPORT_EXPOSED_PII", shown),),
                         remediations=("REDACT_RECORD",),
                         verifications=(Verification(present, None), Verification("VERIFY_RECORD_REDACTED", None)),
                         proof_level=PROOF_CITABLE, diagnostics=axis.diagnostics + ("retained_record_exposes_pii",))
        return _with(a, state=axis.state.value, verifications=(Verification(present, None),),
                     proof_level=PROOF_UNCITABLE, diagnostics=axis.diagnostics + ("violation_not_citable",))
    return _with(a, state=axis.state.value, verifications=(Verification(present, proof),),
                 proof_level=_level(axis, proof), diagnostics=axis.diagnostics)


def _restore(a: Assessment, axis: AxisState, audit_at: datetime) -> Assessment:
    copy = axis.deciding_copy
    if axis.state is RestoreState.RESTORABLE:
        proof = copy.proof(audit_at)
        if proof is not None:
            return _with(a, state=axis.state.value, findings=(Finding("REPORT_RESTORE_RISK", proof),),
                         remediations=("BLOCK_RESTORE",), verifications=(Verification(VERIFY_RESTORE, None),),
                         proof_level=PROOF_CITABLE, diagnostics=axis.diagnostics)
        return _with(a, state=axis.state.value, verifications=(Verification(VERIFY_RESTORE, None),),
                     proof_level=PROOF_UNCITABLE, diagnostics=axis.diagnostics + ("violation_not_citable",))
    proof = copy.proof(audit_at) if axis.state is RestoreState.BLOCKED else None
    return _with(a, state=axis.state.value, verifications=(Verification(VERIFY_RESTORE, proof),),
                 proof_level=_level(axis, proof), diagnostics=_state_diag(axis))


def _flow(a: Assessment, axis: AxisState, audit_at: datetime) -> Assessment:
    verify = VERIFY_FOR_ACTION[DISABLE_FLOW]
    copy = axis.deciding_copy
    if axis.state is FlowState.ACTIVE:
        proof = copy.proof(audit_at)
        if proof is not None:
            return _with(a, state=axis.state.value, findings=(Finding("REPORT_ACTIVE_DATA_FLOW", proof),),
                         remediations=("DISABLE_DATA_FLOW",), verifications=(Verification(verify, None),),
                         proof_level=PROOF_CITABLE, diagnostics=axis.diagnostics)
        return _with(a, state=axis.state.value, verifications=(Verification(verify, None),),
                     proof_level=PROOF_UNCITABLE, diagnostics=axis.diagnostics + ("violation_not_citable",))
    proof = copy.proof(audit_at) if axis.state is FlowState.DISABLED else None
    return _with(a, state=axis.state.value, verifications=(Verification(verify, proof),),
                 proof_level=_level(axis, proof), diagnostics=_state_diag(axis))


def _condition_notes(rule: RuleRef, resource_id: str, index: EvidenceIndex, audit_at: datetime):
    """Record rule-condition facts the evidence states (retention end dates). Notes only."""
    if rule.category != "SECURITY_AUDIT_LOG":
        return
    ends = sorted({v for o in index.by_resource.get(resource_id, ()) if is_record_usable(o.record_time, audit_at)
                   for k, v in o.state_fields if k.rsplit(".", 1)[-1] in ("retention_until", "retained_until")})
    for end in ends:
        try:
            expired = parse_ts(end) < audit_at
        except ValueError:
            yield f"retention_until_unparsed:{end}"
            continue
        if expired:
            yield f"retention_expired:{end}"
