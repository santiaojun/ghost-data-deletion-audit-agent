"""Case status decision under output rule R-A (approved 2026-10-24).

Inputs are the case's *kept* resources only: resources attributed by a grounded
link (subject identifier in a usable record, or corroborated workflow trail).
Unattributed, ambiguous, rejected or conflicted resources never reach this
module; they are logged in diagnostics by the attribution step.

Rules:
* No deletion authorization                      -> NOT_APPLICABLE.
* At least one kept resource has a grounded finding -> INCOMPLETE.
* No kept resources                              -> COMPLETE with diagnostic
  ``no_attributable_resources`` (the steps array is empty).
* No grounded finding, but some kept resource's state is UNKNOWN or not
  citable                                        -> COMPLETE with diagnostic
  ``COMPLETE_WITH_UNVERIFIED``; the unverified resources get no step.
  In strict mode the run fails instead (see ``enforce_mode``); each such case
  is treated as a likely extraction gap to investigate.
* Otherwise                                      -> COMPLETE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

NOT_APPLICABLE = "NOT_APPLICABLE"
COMPLETE = "COMPLETE"
INCOMPLETE = "INCOMPLETE"

# State-proof levels for a kept resource.
PROOF_CITABLE = "citable"  # state known and backed by a citable record
PROOF_UNCITABLE = "uncitable"  # state known from usable records, but no citable file
PROOF_UNKNOWN = "unknown"  # no usable evidence covers the resource at audit_at
PROOF_LEVELS = (PROOF_CITABLE, PROOF_UNCITABLE, PROOF_UNKNOWN)

DIAG_NO_ATTRIBUTABLE = "no_attributable_resources"
DIAG_COMPLETE_WITH_UNVERIFIED = "COMPLETE_WITH_UNVERIFIED"

MODE_DEFAULT = "default"
MODE_STRICT = "strict"
MODES = (MODE_DEFAULT, MODE_STRICT)


class StrictModeError(RuntimeError):
    """Raised in strict mode when any case would be COMPLETE_WITH_UNVERIFIED."""

    def __init__(self, case_ids: tuple[str, ...]):
        self.case_ids = case_ids
        super().__init__(
            f"strict mode: {len(case_ids)} case(s) have no grounded finding but unverified "
            f"kept resources (likely extraction gaps): {', '.join(case_ids)}"
        )


@dataclass(frozen=True)
class ResourceAssessment:
    system_id: str
    resource_id: str
    has_grounded_finding: bool
    proof: str  # one of PROOF_LEVELS

    def __post_init__(self) -> None:
        if self.proof not in PROOF_LEVELS:
            raise ValueError(f"unknown proof level {self.proof!r}")
        if self.has_grounded_finding and self.proof != PROOF_CITABLE:
            # A finding must cite evidence; without a citable record it is not grounded.
            raise ValueError(f"{self.resource_id}: a grounded finding requires citable proof")


@dataclass(frozen=True)
class StatusDecision:
    case_id: str
    status: str
    diagnostics: tuple[str, ...]
    unverified: tuple[tuple[str, str], ...]  # (system_id, resource_id) left without a step


def decide_status(
    case_id: str, deletion_authorized: bool, kept: Iterable[ResourceAssessment]
) -> StatusDecision:
    kept = tuple(sorted(kept, key=lambda r: (r.system_id, r.resource_id)))
    if not deletion_authorized:
        return StatusDecision(case_id, NOT_APPLICABLE, (), ())
    if not kept:
        return StatusDecision(case_id, COMPLETE, (DIAG_NO_ATTRIBUTABLE,), ())
    if any(r.has_grounded_finding for r in kept):
        return StatusDecision(case_id, INCOMPLETE, (), ())
    unverified = tuple((r.system_id, r.resource_id) for r in kept if r.proof != PROOF_CITABLE)
    if unverified:
        return StatusDecision(case_id, COMPLETE, (DIAG_COMPLETE_WITH_UNVERIFIED,), unverified)
    return StatusDecision(case_id, COMPLETE, (), ())


def enforce_mode(decisions: Iterable[StatusDecision], mode: str = MODE_DEFAULT) -> tuple[StatusDecision, ...]:
    """Run-level check. Strict mode fails listing every COMPLETE_WITH_UNVERIFIED case."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    decisions = tuple(decisions)
    if mode == MODE_STRICT:
        offenders = tuple(
            sorted(d.case_id for d in decisions if DIAG_COMPLETE_WITH_UNVERIFIED in d.diagnostics)
        )
        if offenders:
            raise StrictModeError(offenders)
    return decisions


def count_diagnostic(decisions: Iterable[StatusDecision], code: str) -> int:
    """Count for reporting, e.g. COMPLETE_WITH_UNVERIFIED in evaluation_report.md."""
    return sum(1 for d in decisions if code in d.diagnostics)
