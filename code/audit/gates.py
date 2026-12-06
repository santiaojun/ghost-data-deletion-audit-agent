"""Split visibility gates for evidence at a case's audit_at (approved 2026-10-24).

Two different questions are asked of every piece of evidence:

* Attribution and state: may this record be used to decide who a resource
  belongs to and what state it is in? Yes when the record's own time
  (log line timestamp, observed_at, recorded_at, inner snapshot captured_at,
  row updated_at) is <= audit_at.

* Citation: may this file be cited as evidence_id in a step? Yes only when the
  file's manifest captured_at is <= audit_at, i.e. the file existed at audit time.

A record can therefore be usable but not citable (case_09: log lines stamped
before audit_at inside a file captured after it), and a file can be citable
while some of its records are not usable (the evidence_13 / evidence_36 trap
rows recorded two days after the file's capture time).
"""

from __future__ import annotations

from datetime import datetime

from audit.timeutil import is_visible


def is_record_usable(record_time: datetime, audit_at: datetime) -> bool:
    """Record may inform attribution and state reconstruction."""
    return is_visible(record_time, audit_at)


def is_citable(manifest_captured_at: datetime, audit_at: datetime) -> bool:
    """File may be cited as a step's evidence_id."""
    return is_visible(manifest_captured_at, audit_at)


def is_citable_record(record_time: datetime, manifest_captured_at: datetime, audit_at: datetime) -> bool:
    """A record can back a cited finding or verification only if both gates pass."""
    return is_record_usable(record_time, audit_at) and is_citable(manifest_captured_at, audit_at)
