"""Metamorphic tests over all 518 evaluation cases: each transform must leave output.csv byte-identical.

    python code/evaluation/metamorphic.py       # prints a Markdown result table

Each transform is applied to a fresh copy of dataset/ in a temporary folder;
the full pipeline then runs on the copy and its output is compared with the
output of the unmodified dataset.

* shuffle_rows: every CSV's data rows in a seeded random order;
* email_case_padding: request emails upper-cased and padded with spaces;
* reported_status: every request's reported_status replaced by another value;
* post_audit_events: for every case, activity rows dated one second after
  its audit_at that claim the treatment of each resource in its output is
  done (SUCCESS), plus a LINK_RESOURCE_IDENTITY to a different user. Rows on
  a resource that another case audits at or after that time are skipped,
  because they are legitimately visible to that case;
* duplicate_observation: one log line that decides a case's state (the
  account_5762 lookup in evidence_01) is written twice.
"""

from __future__ import annotations

import csv
import io
import random
import shutil
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import json  # noqa: E402

from audit.io.loaders import load_dataset  # noqa: E402
from audit.ordering import sort_case_ids  # noqa: E402
from audit.pipeline import Auditor, serialize_steps  # noqa: E402
from audit.timeutil import format_ts, parse_ts  # noqa: E402

DATASET = REPO_ROOT / "dataset"
SEED = 20261025
STATUS_ROTATION = {"COMPLETE": "NOT_STARTED", "NOT_STARTED": "PARTIALLY_COMPLETE", "PARTIALLY_COMPLETE": "COMPLETE"}
CLAIM_FOR = {
    "DELETE_RECORD": "DELETE_RECORD", "REDACT_RECORD": "REDACT_RECORD", "ANONYMIZE_RECORD": "ANONYMIZE_RECORD",
    "DISABLE_DATA_FLOW": "DISABLE_DATA_FLOW", "BLOCK_RESTORE": "BLOCK_RESTORE",
    "VERIFY_RECORD_ABSENT": "DELETE_RECORD", "VERIFY_RECORD_REDACTED": "REDACT_RECORD",
    "VERIFY_RECORD_ANONYMIZED": "ANONYMIZE_RECORD", "VERIFY_DATA_FLOW_DISABLED": "DISABLE_DATA_FLOW",
    "VERIFY_RESTORE_BLOCKED": "BLOCK_RESTORE",
}


def run_output(root: Path) -> bytes:
    """Audit every eval case of the dataset at ``root``; return the output CSV bytes."""
    ds = load_dataset(root)
    auditor = Auditor(ds, REPO_ROOT, use_cache=False)
    by_id = {r.case_id: r for r in ds.deletion_requests}
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("case_id", "deletion_status", "steps_json"))
    for cid in sort_case_ids(by_id):
        result = auditor.audit(by_id[cid])
        writer.writerow((cid, result.status, serialize_steps(result.steps)))
    return buf.getvalue().encode("utf-8")


def _rewrite_csv(path: Path, fn) -> None:
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header, rows = reader.fieldnames, list(reader)
    rows = fn(rows)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def shuffle_rows(root: Path, baseline: dict) -> str:
    rng = random.Random(SEED)
    names = sorted(p.name for p in root.glob("*.csv") if p.name != "output.csv")
    for name in names:
        _rewrite_csv(root / name, lambda rows: rng.sample(rows, len(rows)))
    return f"{len(names)} CSV files shuffled (seed {SEED})"


def email_case_padding(root: Path, baseline: dict) -> str:
    def fn(rows):
        for r in rows:
            r["email"] = f"  {r['email'].upper()} "
        return rows
    _rewrite_csv(root / "deletion_requests.csv", fn)
    return "518 request emails upper-cased and padded"


def reported_status(root: Path, baseline: dict) -> str:
    def fn(rows):
        for r in rows:
            r["reported_status"] = STATUS_ROTATION[r["reported_status"]]
        return rows
    _rewrite_csv(root / "deletion_requests.csv", fn)
    return "518 reported_status values rotated"


def post_audit_events(root: Path, baseline: dict) -> str:
    with (root / "deletion_requests.csv").open(encoding="utf-8", newline="") as fh:
        requests = {r["case_id"]: r for r in csv.DictReader(fh)}
    # Latest audit_at of any case whose output mentions each resource.
    last_audit: dict[str, object] = {}
    for cid, steps in baseline.items():
        at = parse_ts(requests[cid]["audit_at"])
        for s in steps:
            last_audit[s["resource_id"]] = max(last_audit.get(s["resource_id"], at), at)
    added = []
    n = 0
    for cid in sorted(baseline):
        when = parse_ts(requests[cid]["audit_at"]) + timedelta(seconds=1)
        for s in baseline[cid]:
            rid, claim = s["resource_id"], CLAIM_FOR.get(s["operation"])
            if claim is None or last_audit[rid] >= when:
                continue
            for etype, details in ((claim, f"Synthetic post-audit claim: {claim} completed for {rid}."),
                                   ("LINK_RESOURCE_IDENTITY",
                                    f"Data catalog linked {rid} ({rid}) to someone.else@example.net and user_999999.")):
                n += 1
                added.append({"activity_id": f"activity_meta_{n}", "event_time": format_ts(when),
                              "event_type": etype, "source_system": "deletion_worker" if etype == claim else
                              "data_catalog", "target_system": s["system_id"], "resource_id": rid,
                              "reported_result": "SUCCESS", "details": details})
    _rewrite_csv(root / "system_activity.csv", lambda rows: rows + added)
    return f"{len(added)} activity rows added, each 1 s after its case's audit_at"


def duplicate_observation(root: Path, baseline: dict) -> str:
    path = root / "evidence" / "logs" / "service_events_ap_south_20260915.log"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    i = next(k for k, line in enumerate(lines) if "resource_id=account_5762" in line)
    lines.insert(i + 1, lines[i])
    path.write_text("".join(lines), encoding="utf-8")
    return f"evidence_01 line {i + 1} (account_5762 lookup) duplicated"


TRANSFORMS = (shuffle_rows, email_case_padding, reported_status, post_audit_events, duplicate_observation)


def run_all() -> list[tuple[str, str, bool, int]]:
    baseline_bytes = run_output(DATASET)
    rows = list(csv.DictReader(io.StringIO(baseline_bytes.decode("utf-8"))))
    baseline = {r["case_id"]: json.loads(r["steps_json"]) for r in rows}
    results = []
    for transform in TRANSFORMS:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            shutil.copytree(DATASET, root)
            note = transform(root, baseline)
            out = run_output(root)
        diff = sum(a != b for a, b in zip(out.decode("utf-8").splitlines(), baseline_bytes.decode("utf-8").splitlines()))
        results.append((transform.__name__, note, out == baseline_bytes, diff))
    return results


def main() -> int:
    results = run_all()
    print("| transform | change | identical output.csv | rows differing |")
    print("|---|---|---|---|")
    for name, note, same, diff in results:
        print(f"| {name} | {note} | {'yes' if same else 'NO'} | {diff} |")
    return 0 if all(same for _, _, same, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
