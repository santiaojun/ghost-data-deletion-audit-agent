import csv
import json

import pytest

from audit.ordering import OrderingError, sort_case_ids, step_sort_key
from conftest import REAL_DATASET


def test_case_ids_natural_order():
    assert sort_case_ids(["case_100", "case_33", "case_99"]) == ["case_33", "case_99", "case_100"]


def test_case_ids_lexicographic_order():
    assert sort_case_ids(["case_100", "case_33", "case_99"], mode="lexicographic") == [
        "case_100",
        "case_33",
        "case_99",
    ]


def test_natural_sort_is_deterministic_on_ties():
    assert sort_case_ids(["case_1", "case_01"]) == ["case_01", "case_1"]


def test_unknown_mode_rejected():
    with pytest.raises(OrderingError):
        sort_case_ids(["case_1"], mode="random")


def _step(phase, op, system, resource):
    return {"phase": phase, "operation": op, "system_id": system, "resource_id": resource}


def test_step_key_phase_then_operation_then_ids():
    steps = [
        _step("VERIFICATION", "VERIFY_RECORD_ABSENT", "account_service", "account_1"),
        _step("REMEDIATION", "DELETE_RECORD", "account_service", "account_1"),
        _step("REMEDIATION", "DISABLE_DATA_FLOW", "integration_service", "data_flow_1"),
        _step("FINDING", "REPORT_RESTORE_RISK", "backup_service", "backup_1"),
        _step("FINDING", "REPORT_REMAINING_RECORD", "search_service", "search_1"),
        _step("FINDING", "REPORT_REMAINING_RECORD", "account_service", "account_1"),
    ]
    ordered = sorted(steps, key=step_sort_key)
    assert [(s["operation"], s["resource_id"]) for s in ordered] == [
        ("REPORT_REMAINING_RECORD", "account_1"),
        ("REPORT_REMAINING_RECORD", "search_1"),
        ("REPORT_RESTORE_RISK", "backup_1"),
        ("DISABLE_DATA_FLOW", "data_flow_1"),
        ("DELETE_RECORD", "account_1"),
        ("VERIFY_RECORD_ABSENT", "account_1"),
    ]


def test_step_resource_ids_use_plain_string_order():
    a = _step("FINDING", "REPORT_REMAINING_RECORD", "search_service", "search_10")
    b = _step("FINDING", "REPORT_REMAINING_RECORD", "search_service", "search_9")
    assert sorted([b, a], key=step_sort_key) == [a, b]


def test_step_key_rejects_phase_operation_mismatch():
    with pytest.raises(OrderingError):
        step_sort_key(_step("FINDING", "DELETE_RECORD", "s", "r"))
    with pytest.raises(OrderingError):
        step_sort_key(_step("FINDING", "PURGE", "s", "r"))


@pytest.mark.skipif(not REAL_DATASET.is_dir(), reason="participant dataset not present")
def test_sample_answers_already_satisfy_step_key():
    # Contract check only: the public answers are used to validate the sort
    # key, never as prediction input.
    with (REAL_DATASET / "sample_output.csv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            steps = json.loads(row["steps_json"])
            assert steps == sorted(steps, key=step_sort_key), row["case_id"]
