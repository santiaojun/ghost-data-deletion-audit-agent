"""Per-case immutable context.

``CaseContext`` is the only view of a request that decision modules receive.
It deliberately has no ``reported_status``: the workflow's claim is not
evidence and must not influence any decision. That claim lives in a separate
``CaseDiagnostics`` object used only for debugging and reporting.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from audit.io.loaders import DeletionRequest


@dataclass(frozen=True)
class CaseContext:
    case_id: str
    email: str  # normalized (strip + lower)
    audit_at: datetime  # the only "now" for this case; cutoff is inclusive
    requested_at: datetime
    reported_at: datetime
    request_text: str


@dataclass(frozen=True)
class CaseDiagnostics:
    """Workflow claims kept for diagnostics only. Never pass to decision code."""

    case_id: str
    reported_status: str

    def as_dict(self) -> dict:
        """For the diagnostics ledger only."""
        return {"reported_status": self.reported_status}


def build_case_context(request: DeletionRequest) -> CaseContext:
    return CaseContext(
        case_id=request.case_id,
        email=request.email,
        audit_at=request.audit_at,
        requested_at=request.requested_at,
        reported_at=request.reported_at,
        request_text=request.request_text,
    )


def build_case_diagnostics(request: DeletionRequest) -> CaseDiagnostics:
    return CaseDiagnostics(case_id=request.case_id, reported_status=request.reported_status)
