import pytest

from audit.io.validators import PreflightError, format_reconciliation, preflight
from conftest import MINIMAL_FILES, REAL_DATASET, REQ_HEADER, write_dataset


def _errors(root):
    return preflight(root, raise_on_error=False).errors


def test_minimal_dataset_passes(mini_dataset):
    report = preflight(mini_dataset)
    assert report.ok and report.dataset is not None
    assert report.manifest.ok


def test_duplicate_case_id_detected(tmp_path):
    row = "case_33,a@x.com,2026-01-01T00:00:00Z,COMPLETE,2026-01-01T00:00:00Z,2026-01-01T00:00:00Z,delete\n"
    write_dataset(tmp_path, {"deletion_requests.csv": REQ_HEADER + row + row})
    errors = _errors(tmp_path)
    assert any("duplicate case_id 'case_33'" in e for e in errors)


@pytest.mark.parametrize(
    "filename,key",
    [
        ("user_identities.csv", "user_id"),
        ("user_audit_log.csv", "audit_id"),
        ("system_activity.csv", "activity_id"),
        ("deletion_rules.csv", "rule_id"),
    ],
)
def test_duplicate_primary_ids_detected(tmp_path, filename, key):
    header, row = MINIMAL_FILES[filename].splitlines()[:2]
    write_dataset(tmp_path, {filename: f"{header}\n{row}\n{row}\n"})
    assert any(f"duplicate {key}" in e for e in _errors(tmp_path))


def test_duplicate_file_id_detected(tmp_path):
    manifest = (
        "file_id,file_path,origin,captured_at\n"
        "evidence_1,evidence/logs/a.log,o,2026-01-02T00:00:00Z\n"
        "evidence_1,evidence/logs/b.log,o,2026-01-02T00:00:00Z\n"
    )
    write_dataset(tmp_path, {"evidence_files.csv": manifest}, {"evidence/logs/a.log": "x", "evidence/logs/b.log": "y"})
    assert any("duplicate file_id 'evidence_1'" in e for e in _errors(tmp_path))


def test_manifest_entry_missing_on_disk(tmp_path):
    write_dataset(tmp_path, evidence={})
    report = preflight(tmp_path, raise_on_error=False)
    assert report.manifest.missing_on_disk == ("evidence/logs/a.log",)
    assert not report.ok


def test_file_on_disk_not_in_manifest(tmp_path):
    write_dataset(tmp_path, evidence={"evidence/logs/a.log": "x", "evidence/images/extra.png": "x"})
    report = preflight(tmp_path, raise_on_error=False)
    assert report.manifest.unlisted_on_disk == ("evidence/images/extra.png",)
    assert not report.ok
    assert "MISMATCH" in format_reconciliation(report)


def test_manifest_path_escaping_evidence_dir(tmp_path):
    manifest = "file_id,file_path,origin,captured_at\nevidence_1,../outside.txt,o,2026-01-02T00:00:00Z\n"
    write_dataset(tmp_path, {"evidence_files.csv": manifest}, evidence={})
    assert any("escapes dataset/evidence" in e for e in _errors(tmp_path))


def test_missing_required_column(tmp_path):
    write_dataset(tmp_path, {"deletion_rules.csv": "rule_id,data_category,condition\nrule_1,USER_PROFILE,Always\n"})
    assert any("missing required column(s) ['required_action']" in e for e in _errors(tmp_path))


def test_invalid_enum(tmp_path):
    write_dataset(tmp_path, {"deletion_rules.csv": "rule_id,data_category,condition,required_action\nrule_1,X,Always,PURGE\n"})
    assert any("required_action='PURGE'" in e for e in _errors(tmp_path))


def test_naive_timestamp_in_csv_rejected(tmp_path):
    row = "case_33,a@x.com,2026-01-01T00:00:00,COMPLETE,2026-01-01T00:00:00Z,2026-01-01T00:00:00Z,delete\n"
    write_dataset(tmp_path, {"deletion_requests.csv": REQ_HEADER + row})
    assert any("requested_at" in e and "offset-aware" in e for e in _errors(tmp_path))


def test_malformed_row_width(tmp_path):
    write_dataset(tmp_path, {"deletion_rules.csv": "rule_id,data_category,condition,required_action\nrule_1,X,Always\n"})
    report = preflight(tmp_path, raise_on_error=False)
    assert any("has 3 field(s)" in e for e in report.errors)
    rules = next(t for t in report.tables if t.table == "deletion_rules")
    assert rules.rows_on_disk == 1 and rules.rows_malformed == 1


def test_raises_preflight_error_by_default(tmp_path):
    write_dataset(tmp_path, evidence={})
    with pytest.raises(PreflightError):
        preflight(tmp_path)


@pytest.mark.skipif(not REAL_DATASET.is_dir(), reason="participant dataset not present")
def test_real_dataset_reconciles():
    report = preflight(REAL_DATASET)
    counts = {t.table: (t.rows_on_disk, t.rows_loaded) for t in report.tables}
    assert counts["deletion_requests"] == (518, 518)
    assert counts["sample_deletion_requests"] == (32, 32)
    assert report.manifest.manifest_entries == report.manifest.files_on_disk == report.manifest.matched == 94
