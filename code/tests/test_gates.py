"""Split time gates: record time for attribution/state, manifest time for citation."""

import json

import pytest

from audit.gates import is_citable, is_citable_record, is_record_usable
from audit.io.loaders import load_dataset
from audit.timeutil import parse_ts
from conftest import REAL_DATASET

AUDIT_AT = parse_ts("2026-09-16T09:00:00Z")


def test_record_usable_at_and_before_cutoff_only():
    assert is_record_usable(parse_ts("2026-09-16T09:00:00Z"), AUDIT_AT)
    assert is_record_usable(parse_ts("2026-09-16T08:52:49Z"), AUDIT_AT)
    assert not is_record_usable(parse_ts("2026-09-16T09:00:01Z"), AUDIT_AT)


def test_citation_uses_manifest_time():
    assert is_citable(parse_ts("2026-09-16T09:00:00Z"), AUDIT_AT)
    assert not is_citable(parse_ts("2026-09-18T11:55:24Z"), AUDIT_AT)


def test_usable_but_not_citable_record():
    record, manifest = parse_ts("2026-09-16T08:57:34Z"), parse_ts("2026-09-18T11:55:24Z")
    assert is_record_usable(record, AUDIT_AT)
    assert not is_citable_record(record, manifest, AUDIT_AT)


def test_citable_file_with_unusable_record():
    record, manifest = parse_ts("2026-08-14T09:00:00Z"), parse_ts("2026-08-12T09:00:00Z")
    audit_at = parse_ts("2026-08-12T09:00:00Z")
    assert is_citable(manifest, audit_at)
    assert not is_record_usable(record, audit_at)
    assert not is_citable_record(record, manifest, audit_at)


# ---------------------------------------------------------------------------
# Real participant data (skipped when dataset/ is absent)
# ---------------------------------------------------------------------------

needs_dataset = pytest.mark.skipif(not REAL_DATASET.is_dir(), reason="participant dataset not present")


@pytest.fixture(scope="module")
def ds():
    return load_dataset(REAL_DATASET)


def _case(ds, case_id):
    for req in ds.sample_deletion_requests + ds.deletion_requests:
        if req.case_id == case_id:
            return req
    raise KeyError(case_id)


def _manifest(ds, file_id):
    return next(e for e in ds.evidence_files if e.file_id == file_id)


def _trace_lines(path, trace_id):
    return [line for line in path.read_text(encoding="utf-8").splitlines() if f'"{trace_id}"' in line]


@needs_dataset
def test_case_09_record_time_attribution(ds):
    """account_3960 and audit_record_4902 are linked to user_61 only by log lines
    stamped before audit_at inside evidence_06, whose manifest time is after audit_at."""
    case = _case(ds, "case_09")
    ev06 = _manifest(ds, "evidence_06")
    assert not is_citable(ev06.captured_at, case.audit_at)

    expectations = {
        "tr-9028396": ("user_61", "audit_record_4902"),  # audit_record_query_started subject_ref -> read_completed
        "tr-1463969": ("k.appiah88@gmail.com", "account_3960"),  # profile_lookup_started -> completed (404)
    }
    for trace_id, (identifier, resource_id) in expectations.items():
        lines = _trace_lines(ev06.abs_path, trace_id)
        assert any(identifier in line for line in lines), trace_id
        assert any(resource_id in line for line in lines), trace_id
        for line in lines:
            line_time = parse_ts(line[:20])
            assert is_record_usable(line_time, case.audit_at), line[:60]
            assert not is_citable_record(line_time, ev06.captured_at, case.audit_at)

    # The finding for backup_4978 cites evidence_93, which passes both gates.
    ev93 = _manifest(ds, "evidence_93")
    assert is_citable(ev93.captured_at, case.audit_at)


@needs_dataset
@pytest.mark.parametrize(
    "case_id,file_id,resource_id",
    [("case_135", "evidence_13", "account_1417"), ("case_383", "evidence_36", "account_5043")],
)
def test_trap_rows_recorded_after_manifest_time(ds, case_id, file_id, resource_id):
    """The file is citable (manifest time == audit_at) but the FOUND row, recorded two
    days later, must be invisible; only the NOT_FOUND row at audit_at is usable."""
    case = _case(ds, case_id)
    ev = _manifest(ds, file_id)
    assert ev.captured_at == case.audit_at
    assert is_citable(ev.captured_at, case.audit_at)

    rows = [r for r in json.loads(ev.abs_path.read_text(encoding="utf-8"))["records"] if r["resource_id"] == resource_id]
    by_result = {r["result"]: parse_ts(r["recorded_at"]) for r in rows}
    assert set(by_result) == {"NOT_FOUND", "FOUND"}
    assert is_record_usable(by_result["NOT_FOUND"], case.audit_at)
    assert is_citable_record(by_result["NOT_FOUND"], ev.captured_at, case.audit_at)
    assert not is_record_usable(by_result["FOUND"], case.audit_at)
    assert not is_citable_record(by_result["FOUND"], ev.captured_at, case.audit_at)
