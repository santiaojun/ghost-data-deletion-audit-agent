"""CaseContext isolation plus static guards for the standing engineering rules."""

import dataclasses
import re

import pytest

from audit.context import CaseContext, build_case_context, build_case_diagnostics
from audit.io.loaders import load_dataset
from conftest import CODE_DIR

AUDIT_DIR = CODE_DIR / "audit"


def test_case_context_has_no_reported_status(mini_dataset):
    req = load_dataset(mini_dataset).deletion_requests[0]
    ctx = build_case_context(req)
    assert "reported_status" not in {f.name for f in dataclasses.fields(CaseContext)}
    assert not hasattr(ctx, "reported_status")
    assert ctx.email == "alice@example.com"
    assert ctx.audit_at == req.audit_at


def test_diagnostics_hold_reported_status(mini_dataset):
    req = load_dataset(mini_dataset).deletion_requests[0]
    assert build_case_diagnostics(req).reported_status == "COMPLETE"


def test_case_context_is_frozen(mini_dataset):
    ctx = build_case_context(load_dataset(mini_dataset).deletion_requests[0])
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.audit_at = None  # type: ignore[misc]


def _sources():
    return sorted(AUDIT_DIR.rglob("*.py"))


# Only loading code and the context module may name the workflow claim.
REPORTED_STATUS_ALLOWED = {"io/loaders.py", "io/validators.py", "context.py"}


def test_reported_status_not_referenced_by_decision_modules():
    offenders = [
        p.relative_to(AUDIT_DIR).as_posix()
        for p in _sources()
        if "reported_status" in p.read_text(encoding="utf-8")
        and p.relative_to(AUDIT_DIR).as_posix() not in REPORTED_STATUS_ALLOWED
    ]
    assert offenders == []


WALL_CLOCK = re.compile(r"\b(datetime\.now|datetime\.utcnow|datetime\.today|date\.today|time\.time|time\.monotonic)\s*\(")


# Run metadata only (usage-ledger timestamps, call latency); never decision input.
WALL_CLOCK_ALLOWED = {"llm/clock.py"}


def test_no_wall_clock_reads_in_audit_package():
    offenders = [p.relative_to(AUDIT_DIR).as_posix() for p in _sources()
                 if WALL_CLOCK.search(p.read_text(encoding="utf-8"))
                 and p.relative_to(AUDIT_DIR).as_posix() not in WALL_CLOCK_ALLOWED]
    assert offenders == []


NO_RANDOM = re.compile(r"^\s*(import random|from random import)", re.MULTILINE)


def test_no_randomness_in_audit_package():
    assert [p.name for p in _sources() if NO_RANDOM.search(p.read_text(encoding="utf-8"))] == []
