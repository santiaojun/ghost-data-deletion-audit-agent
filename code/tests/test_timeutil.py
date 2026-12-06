from datetime import datetime, timedelta, timezone

import pytest

from audit.timeutil import (
    TimestampError,
    compare_ts,
    format_ts,
    is_after_cutoff,
    is_visible,
    parse_ts,
)

AUDIT_AT = parse_ts("2026-09-03T11:30:00Z")


def test_parse_returns_aware_utc():
    ts = parse_ts("2026-09-03T11:30:00Z")
    assert ts.tzinfo is not None
    assert ts.utcoffset() == timedelta(0)
    assert ts == datetime(2026, 9, 3, 11, 30, tzinfo=timezone.utc)


def test_parse_converts_offset_to_utc():
    assert parse_ts("2026-09-03T13:30:00+02:00") == AUDIT_AT


def test_timestamp_exactly_at_audit_at_is_visible():
    assert is_visible(parse_ts("2026-09-03T11:30:00Z"), AUDIT_AT)
    assert not is_after_cutoff(parse_ts("2026-09-03T11:30:00Z"), AUDIT_AT)


def test_one_second_after_audit_at_is_invisible():
    assert not is_visible(parse_ts("2026-09-03T11:30:01Z"), AUDIT_AT)
    assert is_after_cutoff(parse_ts("2026-09-03T11:30:01Z"), AUDIT_AT)


def test_one_second_before_audit_at_is_visible():
    assert is_visible(parse_ts("2026-09-03T11:29:59Z"), AUDIT_AT)


@pytest.mark.parametrize(
    "bad",
    [
        "2026-09-03T11:30:00",  # naive
        "2026-09-03 11:30:00Z",  # missing T
        "2026-09-03",  # date only
        "2026-13-03T11:30:00Z",  # invalid month
        "2026-02-30T11:30:00Z",  # invalid day
        "",
        "not a time",
    ],
)
def test_naive_or_invalid_string_raises(bad):
    with pytest.raises(TimestampError):
        parse_ts(bad)


def test_non_string_raises():
    with pytest.raises(TimestampError):
        parse_ts(None)  # type: ignore[arg-type]


def test_naive_datetime_rejected_by_comparisons():
    naive = datetime(2026, 9, 3, 11, 30)
    with pytest.raises(TimestampError):
        is_visible(naive, AUDIT_AT)
    with pytest.raises(TimestampError):
        is_visible(AUDIT_AT, naive)
    with pytest.raises(TimestampError):
        compare_ts(naive, AUDIT_AT)


def test_compare_ts():
    earlier = parse_ts("2026-09-03T11:29:59Z")
    assert compare_ts(earlier, AUDIT_AT) == -1
    assert compare_ts(AUDIT_AT, earlier) == 1
    assert compare_ts(AUDIT_AT, parse_ts("2026-09-03T13:30:00+02:00")) == 0


def test_format_round_trip():
    assert format_ts(parse_ts("2026-09-03T13:30:00+02:00")) == "2026-09-03T11:30:00Z"
