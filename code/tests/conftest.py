"""Shared test setup: import path and a minimal valid dataset fixture."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

REAL_DATASET = REPO_ROOT / "dataset"

REQ_HEADER = "case_id,email,requested_at,reported_status,reported_at,audit_at,request_text\n"

MINIMAL_FILES = {
    "deletion_requests.csv": REQ_HEADER
    + "case_33,Alice@Example.COM ,2026-01-01T00:00:00Z,COMPLETE,2026-01-02T00:00:00Z,2026-01-03T00:00:00Z,Please delete my account.\n",
    "sample_deletion_requests.csv": REQ_HEADER
    + "case_01,bob@example.com,2026-01-01T00:00:00Z,NOT_STARTED,2026-01-02T00:00:00Z,2026-01-03T00:00:00Z,Delete everything.\n",
    "sample_output.csv": "case_id,deletion_status,steps_json\ncase_01,NOT_APPLICABLE,[]\n",
    "user_identities.csv": "user_id,name,email,phone,email_hash,updated_at\n"
    "user_1,Alice A,alice@example.com,+1 555 0100,abc,2026-01-01T00:00:00Z\n",
    "user_audit_log.csv": "audit_id,user_id,event_time,field_name,old_value,new_value\n"
    "audit_1,user_1,2025-06-01T00:00:00Z,email,OLD.Alice@Example.com,alice@example.com\n",
    "system_activity.csv": "activity_id,event_time,event_type,source_system,target_system,resource_id,reported_result,details\n"
    "activity_1,2026-01-02T00:00:00Z,DELETE_RECORD,deletion_worker,account_service,account_1,SUCCESS,done\n",
    "deletion_rules.csv": "rule_id,data_category,condition,required_action\nrule_1,USER_PROFILE,Always,DELETE\n",
    "evidence_files.csv": "file_id,file_path,origin,captured_at\n"
    "evidence_1,evidence/logs/a.log,origin_x,2026-01-02T00:00:00Z\n",
    "output.csv": "case_id,deletion_status,steps_json\n",
}
MINIMAL_EVIDENCE = {"evidence/logs/a.log": "2026-01-02T00:00:00Z level=INFO event=x\n"}


def write_dataset(root: Path, overrides: dict | None = None, evidence: dict | None = None) -> Path:
    files = dict(MINIMAL_FILES)
    files.update(overrides or {})
    for name, text in files.items():
        if text is not None:
            (root / name).write_text(text, encoding="utf-8", newline="")
    for rel, text in (MINIMAL_EVIDENCE if evidence is None else evidence).items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    (root / "evidence").mkdir(exist_ok=True)
    return root


@pytest.fixture
def mini_dataset(tmp_path: Path) -> Path:
    return write_dataset(tmp_path)
