import dataclasses

import pytest

from audit.io.loaders import load_dataset, normalize_email


def test_uppercase_email_normalizes_and_keeps_original(mini_dataset):
    ds = load_dataset(mini_dataset)
    req = ds.deletion_requests[0]
    assert req.email == "alice@example.com"
    assert req.email_raw == "Alice@Example.COM "


def test_normalize_email():
    assert normalize_email("  O.ERIKSEN10@YAHOO.COM ") == "o.eriksen10@yahoo.com"


def test_audit_log_email_values_normalized(mini_dataset):
    entry = load_dataset(mini_dataset).user_audit_log[0]
    assert entry.old_value == "OLD.Alice@Example.com"
    assert entry.old_value_norm == "old.alice@example.com"


def test_records_are_frozen(mini_dataset):
    ds = load_dataset(mini_dataset)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ds.deletion_requests[0].email = "x"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        ds.deletion_requests = ()  # type: ignore[misc]
    assert isinstance(ds.system_activity, tuple)


def test_timestamps_are_aware(mini_dataset):
    ds = load_dataset(mini_dataset)
    assert ds.deletion_requests[0].audit_at.utcoffset() is not None
    assert ds.evidence_files[0].captured_at.utcoffset() is not None


def test_evidence_path_resolved(mini_dataset):
    ev = load_dataset(mini_dataset).evidence_files[0]
    assert ev.abs_path.is_file()
    assert ev.file_path == "evidence/logs/a.log"
