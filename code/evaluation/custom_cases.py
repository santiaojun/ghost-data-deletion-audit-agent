"""Three custom evaluation cases, each a self-contained mini dataset run through the real pipeline.

    python code/evaluation/custom_cases.py      # prints a Markdown table of the results

* custom_a: sync resurrection with an active data flow. The search entry was
  deleted, an active connector repopulated it, and the flow is still enabled
  at audit_at.
* custom_b: a negated non-deletion request in Korean ("do not delete this
  account; just email me a copy of my past orders").
* custom_c: a deletion SUCCESS claim and a NOT_FOUND ledger row, both dated
  after audit_at. Neither may change the answer: the record is still PRESENT.
* custom_d: a retained security audit record whose subject reference is still
  the email hash: retained (VERIFY_RECORD_PRESENT) but exposed, so it must be
  redacted, never deleted.
* custom_e: an account tombstone holding only the stable user_id next to a
  deleted profile: compliant, COMPLETE with cited verifications.
* custom_f: two captures with the same timestamp and opposite states for one
  search entry (ledger NOT_FOUND, database bundle record present). The
  documented tie-break (source-kind rank) decides PRESENT in any input order.

The fixtures are fictional; nothing here reads the participant dataset except
deletion_rules.csv (the policy table every case is audited against).
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from audit.identity import email_sha256  # noqa: E402
from audit.io.loaders import load_dataset  # noqa: E402
from audit.ordering import OPERATIONS  # noqa: E402
from audit.pipeline import Auditor  # noqa: E402

REQ_HEADER = "case_id,email,requested_at,reported_status,reported_at,audit_at,request_text"
ACT_HEADER = "activity_id,event_time,event_type,source_system,target_system,resource_id,reported_result,details"
DELETE_TEXT = "Please delete my account and all personal data you hold about me."
KOREAN_NEGATED = "이 계정은 삭제하지 마세요. 지난 주문 내역 사본만 이메일로 보내 주세요."


def ledger(exported_at: str, rows: list[tuple[str, str, str, str, str, str]]) -> str:
    records = [{"recorded_at": t, "system": sys_, "resource_id": rid, "record_type": rt, "result": res,
                "subject_reference": subj} for t, sys_, rid, rt, res, subj in rows]
    return json.dumps({"exported_at": exported_at, "origin": "custom_ledger", "record_count": len(records),
                       "records": records}, indent=1)


def bundle(exported_at: str, snapshots: list[tuple[str, str, str, list[dict]]]) -> str:
    return json.dumps({"exported_at": exported_at, "source": "custom_bundle", "snapshots": [
        {"captured_at": t, "data_store": store, "collection": coll, "records": recs}
        for t, store, coll, recs in snapshots]}, indent=1)


def steps(*rows):
    return [{"step_no": i, "phase": OPERATIONS[op][0], "system_id": s, "resource_id": r, "operation": op,
             "state": OPERATIONS[op][1], "evidence_id": ev} for i, (op, s, r, ev) in enumerate(rows, 1)]


A_EMAIL, C_EMAIL, B_EMAIL = "ines.custom@example.org", "tomas.custom@example.org", "jiwoo.custom@example.org"
D_EMAIL, E_EMAIL, F_EMAIL = "amaru.custom@example.org", "selin.custom@example.org", "kofi.custom@example.org"

CASES = [
    {
        "id": "custom_a",
        "title": "Sync resurrection with an active data flow",
        "summary": ("Deletion requested 09-01. Ledger evidence_901 (captured 09-03) shows search_7001 NOT_FOUND "
                    "on 09-02. Activity: DELETE_RECORD SUCCESS on 09-02, then a connector on data_flow_7001 "
                    "'repopulated downstream resource search_7001' on 09-05. Ledger evidence_902 (captured "
                    "09-20 10:00) shows search_7001 FOUND, data_flow_7001 ACTIVE and account_7001 NOT_FOUND. "
                    "audit_at 09-20 12:00."),
        "email": A_EMAIL, "text": DELETE_TEXT,
        "times": ("2026-09-01T09:00:00Z", "2026-09-03T09:00:00Z", "2026-09-20T12:00:00Z"),
        "activity": [
            ("activity_9001", "2026-09-02T10:00:00Z", "DELETE_RECORD", "deletion_worker", "search_service",
             "search_7001", "SUCCESS", "Deletion worker reported the requested operation as completed."),
            ("activity_9002", "2026-09-05T03:00:00Z", "SYNC_RECORD", "integration_service", "search_service",
             "data_flow_7001", "SUCCESS", "Active connector repopulated downstream resource search_7001."),
        ],
        "evidence": [
            ("evidence_901", "2026-09-03T00:00:00Z", ledger("2026-09-03T00:00:00Z", [
                ("2026-09-02T12:00:00Z", "search_service", "search_7001", "SEARCH_INDEX_ENTRY", "NOT_FOUND", A_EMAIL)])),
            ("evidence_902", "2026-09-20T10:00:00Z", ledger("2026-09-20T10:00:00Z", [
                ("2026-09-20T09:00:00Z", "account_service", "account_7001", "USER_PROFILE", "NOT_FOUND", A_EMAIL),
                ("2026-09-20T09:00:00Z", "search_service", "search_7001", "SEARCH_INDEX_ENTRY", "FOUND", A_EMAIL),
                ("2026-09-20T09:00:00Z", "integration_service", "data_flow_7001", "DATA_FLOW", "ACTIVE", A_EMAIL)])),
        ],
        "expected": ("INCOMPLETE", steps(
            ("REPORT_REMAINING_RECORD", "search_service", "search_7001", "evidence_902"),
            ("REPORT_ACTIVE_DATA_FLOW", "integration_service", "data_flow_7001", "evidence_902"),
            ("DISABLE_DATA_FLOW", "integration_service", "data_flow_7001", ""),
            ("DELETE_RECORD", "search_service", "search_7001", ""),
            ("VERIFY_RECORD_ABSENT", "account_service", "account_7001", ""),
            ("VERIFY_RECORD_ABSENT", "search_service", "search_7001", ""),
            ("VERIFY_DATA_FLOW_DISABLED", "integration_service", "data_flow_7001", ""))),
    },
    {
        "id": "custom_b",
        "title": "Negated non-deletion request in Korean",
        "summary": ("Request text (Korean): 'Do not delete this account. Just email me a copy of my past order "
                    "history.' It contains the verb 'delete' under a negation. A ledger shows the account "
                    "FOUND, which must not matter."),
        "email": B_EMAIL, "text": KOREAN_NEGATED,
        "times": ("2026-09-01T09:00:00Z", "2026-09-03T09:00:00Z", "2026-09-20T12:00:00Z"),
        "activity": [],
        "evidence": [
            ("evidence_904", "2026-09-10T00:00:00Z", ledger("2026-09-10T00:00:00Z", [
                ("2026-09-10T00:00:00Z", "account_service", "account_7002", "USER_PROFILE", "FOUND", B_EMAIL)])),
        ],
        "expected": ("NOT_APPLICABLE", []),
    },
    {
        "id": "custom_c",
        "title": "Deletion success claim dated after audit_at",
        "summary": ("Ledger evidence_905 (captured 09-10) shows account_7003 FOUND. Activity DELETE_RECORD "
                    "SUCCESS at 09-20 13:00 and ledger evidence_906 (captured 09-21) with NOT_FOUND at 09-20 "
                    "13:30 both come after audit_at 09-20 12:00 and must be ignored."),
        "email": C_EMAIL, "text": DELETE_TEXT,
        "times": ("2026-09-01T09:00:00Z", "2026-09-03T09:00:00Z", "2026-09-20T12:00:00Z"),
        "activity": [
            ("activity_9003", "2026-09-20T13:00:00Z", "DELETE_RECORD", "deletion_worker", "account_service",
             "account_7003", "SUCCESS", "Deletion worker reported the requested operation as completed."),
        ],
        "evidence": [
            ("evidence_905", "2026-09-10T00:00:00Z", ledger("2026-09-10T00:00:00Z", [
                ("2026-09-10T00:00:00Z", "account_service", "account_7003", "USER_PROFILE", "FOUND", C_EMAIL)])),
            ("evidence_906", "2026-09-21T00:00:00Z", ledger("2026-09-21T00:00:00Z", [
                ("2026-09-20T13:30:00Z", "account_service", "account_7003", "USER_PROFILE", "NOT_FOUND", C_EMAIL)])),
        ],
        "expected": ("INCOMPLETE", steps(
            ("REPORT_REMAINING_RECORD", "account_service", "account_7003", "evidence_905"),
            ("DELETE_RECORD", "account_service", "account_7003", ""),
            ("VERIFY_RECORD_ABSENT", "account_service", "account_7003", ""))),
    },
    {
        "id": "custom_d",
        "title": "Retained record still exposing an email hash",
        "summary": ("Ledger evidence_907 (captured 09-15) lists account_7004 NOT_FOUND and security audit record "
                    "audit_record_7004 FOUND with subject_reference = sha256 of the subject's email. SECURITY_AUDIT_LOG "
                    "is RETAIN, so the record must stay, but the hash is a prohibited identifier. audit_at 09-20."),
        "email": D_EMAIL, "text": DELETE_TEXT,
        "times": ("2026-09-01T09:00:00Z", "2026-09-03T09:00:00Z", "2026-09-20T12:00:00Z"),
        "activity": [],
        "evidence": [
            ("evidence_907", "2026-09-15T00:00:00Z", ledger("2026-09-15T00:00:00Z", [
                ("2026-09-15T00:00:00Z", "account_service", "account_7004", "USER_PROFILE", "NOT_FOUND", D_EMAIL),
                ("2026-09-15T00:00:00Z", "security_service", "audit_record_7004", "SECURITY_AUDIT_LOG", "FOUND",
                 email_sha256(D_EMAIL))])),
        ],
        "expected": ("INCOMPLETE", steps(
            ("REPORT_EXPOSED_PII", "security_service", "audit_record_7004", "evidence_907"),
            ("REDACT_RECORD", "security_service", "audit_record_7004", ""),
            ("VERIFY_RECORD_ABSENT", "account_service", "account_7004", ""),
            ("VERIFY_RECORD_PRESENT", "security_service", "audit_record_7004", ""),
            ("VERIFY_RECORD_REDACTED", "security_service", "audit_record_7004", ""))),
    },
    {
        "id": "custom_e",
        "title": "Tombstone holding only the user_id (compliant)",
        "summary": ("Bundle evidence_908 (captured 09-15): account_service/customer_profiles is an explicitly empty "
                    "collection, and identity_service/deleted_customer_references holds tombstone_7005 with "
                    "subject_reference user_9005 and name, email, phone and email_hash all null. audit_at 09-20."),
        "email": E_EMAIL, "text": DELETE_TEXT,
        "times": ("2026-09-01T09:00:00Z", "2026-09-03T09:00:00Z", "2026-09-20T12:00:00Z"),
        "activity": [],
        "evidence": [
            ("evidence_908", "2026-09-15T00:00:00Z", bundle("2026-09-15T00:00:00Z", [
                ("2026-09-15T00:00:00Z", "account_service", "customer_profiles", []),
                ("2026-09-15T00:00:00Z", "identity_service", "deleted_customer_references", [
                    {"resource_id": "tombstone_7005", "subject_reference": "user_9005", "full_name": None,
                     "email": None, "phone": None, "email_hash": None, "account_status": "DELETED"}])])),
            ("evidence_909", "2026-09-02T00:00:00Z", ledger("2026-09-02T00:00:00Z", [
                ("2026-09-02T00:00:00Z", "account_service", "account_7005", "USER_PROFILE", "FOUND", E_EMAIL)])),
        ],
        "expected": ("COMPLETE", steps(
            ("VERIFY_RECORD_ABSENT", "account_service", "account_7005", "evidence_908"),
            ("VERIFY_RECORD_REDACTED", "identity_service", "tombstone_7005", "evidence_908"))),
    },
    {
        "id": "custom_f",
        "title": "Same timestamp, opposite states",
        "summary": ("At exactly 09-15 10:00, ledger evidence_910 says search_7006 NOT_FOUND while database bundle "
                    "evidence_911 lists search_7006 with the subject's email. Same copy, same time: the tie-break "
                    "is source-kind rank (bundle 7 > ledger 5), independent of input order. audit_at 09-20."),
        "email": F_EMAIL, "text": DELETE_TEXT,
        "times": ("2026-09-01T09:00:00Z", "2026-09-03T09:00:00Z", "2026-09-20T12:00:00Z"),
        "activity": [],
        "evidence": [
            ("evidence_910", "2026-09-15T10:00:00Z", ledger("2026-09-15T10:00:00Z", [
                ("2026-09-15T10:00:00Z", "search_service", "search_7006", "SEARCH_INDEX_ENTRY", "NOT_FOUND", F_EMAIL)])),
            ("evidence_911", "2026-09-15T10:00:00Z", bundle("2026-09-15T10:00:00Z", [
                ("2026-09-15T10:00:00Z", "search_service", "customer_search_documents", [
                    {"resource_id": "search_7006", "email": F_EMAIL, "display_name": "Kofi Custom"}])])),
        ],
        "expected": ("INCOMPLETE", steps(
            ("REPORT_REMAINING_RECORD", "search_service", "search_7006", "evidence_911"),
            ("DELETE_RECORD", "search_service", "search_7006", ""),
            ("VERIFY_RECORD_ABSENT", "search_service", "search_7006", ""))),
    },
]


def write_case(root: Path, case: dict) -> None:
    req, rep, aud = case["times"]
    users = [("user_9001", "Ines Custom", A_EMAIL), ("user_9002", "Jiwoo Custom", B_EMAIL),
             ("user_9003", "Tomas Custom", C_EMAIL), ("user_9004", "Amaru Custom", D_EMAIL),
             ("user_9005", "Selin Custom", E_EMAIL), ("user_9006", "Kofi Custom", F_EMAIL)]
    files = {
        "deletion_requests.csv": f"{REQ_HEADER}\n{case['id']},{case['email']},{req},COMPLETE,{rep},{aud},"
                                 f"\"{case['text']}\"\n",
        "sample_deletion_requests.csv": f"{REQ_HEADER}\n",
        "sample_output.csv": "case_id,deletion_status,steps_json\n",
        "user_identities.csv": "user_id,name,email,phone,email_hash,updated_at\n" + "".join(
            f"{u},{n},{e},+1 555 0100,{email_sha256(e)},2026-01-01T00:00:00Z\n" for u, n, e in users),
        "user_audit_log.csv": "audit_id,user_id,event_time,field_name,old_value,new_value\n",
        "system_activity.csv": ACT_HEADER + "\n" + "".join(",".join(r) + "\n" for r in case["activity"]),
        "evidence_files.csv": "file_id,file_path,origin,captured_at\n" + "".join(
            f"{fid},evidence/records/{fid}.json,custom_ledger,{t}\n" for fid, t, _ in case["evidence"]),
        "output.csv": "case_id,deletion_status,steps_json\n",
    }
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8", newline="")
    shutil.copyfile(REPO_ROOT / "dataset" / "deletion_rules.csv", root / "deletion_rules.csv")
    (root / "evidence" / "records").mkdir(parents=True)
    for fid, _, body in case["evidence"]:
        (root / "evidence" / "records" / f"{fid}.json").write_text(body, encoding="utf-8")


def run_case(case: dict) -> tuple[str, list[dict]]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_case(root, case)
        ds = load_dataset(root)
        result = Auditor(ds, REPO_ROOT, use_cache=False).audit(ds.deletion_requests[0])
        return result.status, list(result.steps)


def fmt(status: str, rows: list[dict]) -> str:
    body = "<br>".join(f"{s['step_no']}. {s['operation']} {s['resource_id']}"
                       + (f" [{s['evidence_id']}]" if s["evidence_id"] else "") for s in rows)
    return f"**{status}**" + (f"<br>{body}" if body else " `[]`")


def main() -> int:
    lines = ["| case | input summary | expected | actual | result |", "|---|---|---|---|---|"]
    failed = 0
    for case in CASES:
        status, rows = run_case(case)
        ok = (status, rows) == case["expected"]
        failed += not ok
        lines.append(f"| {case['id']}: {case['title']} | {case['summary']} | {fmt(*case['expected'])} | "
                     f"{fmt(status, rows)} | {'PASS' if ok else 'FAIL'} |")
    print("\n".join(lines))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
