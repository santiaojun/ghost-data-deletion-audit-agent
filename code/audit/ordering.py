"""Output ordering: case rows and steps within a case.

Case rows: ``sort_case_ids`` with mode "natural" (default; case_99 < case_100,
matching the organizers' input order) or "lexicographic" (plain string order).
The spec only says "sorted by case_id"; see plan.md Section 10, Row order.

Steps: phase rank, then operation rank in the order of the official operations
table, then system_id and resource_id with plain string comparison.
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Any, Iterable, Mapping

NATURAL = "natural"
LEXICOGRAPHIC = "lexicographic"
CASE_SORT_MODES = (NATURAL, LEXICOGRAPHIC)

PHASES: tuple[str, ...] = ("FINDING", "REMEDIATION", "VERIFICATION")
PHASE_RANK: Mapping[str, int] = MappingProxyType({p: i for i, p in enumerate(PHASES)})

# Official operations table, in table order: operation -> (phase, state).
OPERATIONS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "REPORT_REMAINING_RECORD": ("FINDING", "PRESENT"),
        "REPORT_EXPOSED_PII": ("FINDING", "PRESENT"),
        "REPORT_ACTIVE_DATA_FLOW": ("FINDING", "ACTIVE"),
        "REPORT_RESTORE_RISK": ("FINDING", "ACTIVE"),
        "DISABLE_DATA_FLOW": ("REMEDIATION", "DISABLED"),
        "BLOCK_RESTORE": ("REMEDIATION", "BLOCKED"),
        "DELETE_RECORD": ("REMEDIATION", "ABSENT"),
        "REDACT_RECORD": ("REMEDIATION", "REDACTED"),
        "ANONYMIZE_RECORD": ("REMEDIATION", "ANONYMIZED"),
        "VERIFY_RECORD_ABSENT": ("VERIFICATION", "ABSENT"),
        "VERIFY_RECORD_PRESENT": ("VERIFICATION", "PRESENT"),
        "VERIFY_RECORD_REDACTED": ("VERIFICATION", "REDACTED"),
        "VERIFY_RECORD_ANONYMIZED": ("VERIFICATION", "ANONYMIZED"),
        "VERIFY_DATA_FLOW_DISABLED": ("VERIFICATION", "DISABLED"),
        "VERIFY_RESTORE_BLOCKED": ("VERIFICATION", "BLOCKED"),
    }
)
OPERATION_RANK: Mapping[str, int] = MappingProxyType({op: i for i, op in enumerate(OPERATIONS)})

_DIGITS = re.compile(r"(\d+)")


class OrderingError(ValueError):
    pass


def _natural_key(value: str) -> tuple:
    # re.split with a capture group alternates text, number, text, ... so
    # each position always holds the same type and tuples compare safely.
    parts = _DIGITS.split(value)
    key = tuple(int(p) if i % 2 else p for i, p in enumerate(parts))
    return (key, value)  # raw string breaks ties such as "case_01" vs "case_1"


def sort_case_ids(case_ids: Iterable[str], mode: str = NATURAL) -> list[str]:
    ids = list(case_ids)
    if mode == NATURAL:
        return sorted(ids, key=_natural_key)
    if mode == LEXICOGRAPHIC:
        return sorted(ids)
    raise OrderingError(f"unknown case sort mode {mode!r}; expected one of {CASE_SORT_MODES}")


def _field(step: Any, name: str) -> Any:
    if isinstance(step, Mapping):
        return step[name]
    return getattr(step, name)


def step_sort_key(step: Any) -> tuple[int, int, str, str]:
    """Sort key for a step given as a mapping or an object with matching attributes."""
    phase = _field(step, "phase")
    operation = _field(step, "operation")
    if phase not in PHASE_RANK:
        raise OrderingError(f"unknown phase {phase!r}")
    if operation not in OPERATION_RANK:
        raise OrderingError(f"unknown operation {operation!r}")
    if OPERATIONS[operation][0] != phase:
        raise OrderingError(f"operation {operation!r} does not belong to phase {phase!r}")
    return (PHASE_RANK[phase], OPERATION_RANK[operation], str(_field(step, "system_id")), str(_field(step, "resource_id")))
