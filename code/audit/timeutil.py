"""Single entry point for timestamp parsing and cutoff comparisons.

Every timestamp in the system goes through ``parse_ts`` so that all
comparisons happen between timezone-aware UTC datetimes. Naive or
malformed timestamps are rejected; nothing is guessed.

The audit cutoff is inclusive: an item stamped exactly at ``audit_at`` is
visible, anything later is not. This module never reads the wall clock.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

# ISO-8601 date + time with an explicit offset ("Z" or "+HH:MM").
# Fractional seconds are allowed; a missing offset is not.
_ISO_AWARE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?(Z|[+-]\d{2}:\d{2})$"
)


class TimestampError(ValueError):
    """Raised for a naive, malformed or non-string timestamp."""


def parse_ts(value: str) -> datetime:
    """Parse an ISO-8601 timestamp into an aware UTC datetime.

    Raises TimestampError if the value is not a string, has no UTC offset,
    or is not a valid calendar date/time.
    """
    if not isinstance(value, str):
        raise TimestampError(f"timestamp must be a string, got {type(value).__name__}")
    text = value.strip()
    if not _ISO_AWARE.match(text):
        raise TimestampError(f"not an offset-aware ISO-8601 timestamp: {value!r}")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise TimestampError(f"invalid timestamp {value!r}: {exc}") from exc
    return parsed.astimezone(timezone.utc)


def _require_aware(ts: datetime, name: str) -> None:
    if not isinstance(ts, datetime):
        raise TimestampError(f"{name} must be a datetime, got {type(ts).__name__}")
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise TimestampError(f"{name} is a naive datetime: {ts!r}")


def is_visible(ts: datetime, audit_at: datetime) -> bool:
    """True when ``ts`` is at or before the inclusive cutoff ``audit_at``."""
    _require_aware(ts, "ts")
    _require_aware(audit_at, "audit_at")
    return ts <= audit_at


def is_after_cutoff(ts: datetime, audit_at: datetime) -> bool:
    """True when ``ts`` is strictly later than ``audit_at`` (invisible)."""
    return not is_visible(ts, audit_at)


def compare_ts(a: datetime, b: datetime) -> int:
    """Three-way compare of two aware datetimes: -1, 0 or 1."""
    _require_aware(a, "a")
    _require_aware(b, "b")
    return (a > b) - (a < b)


def format_ts(ts: datetime) -> str:
    """Canonical serialization: UTC, second precision unless sub-second, 'Z' suffix."""
    _require_aware(ts, "ts")
    utc = ts.astimezone(timezone.utc)
    fmt = "%Y-%m-%dT%H:%M:%S.%fZ" if utc.microsecond else "%Y-%m-%dT%H:%M:%SZ"
    return utc.strftime(fmt)
