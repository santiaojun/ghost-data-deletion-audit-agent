"""Fail-fast preflight over the whole participant dataset.

``preflight(dataset_dir)`` checks, before any audit logic runs:

* every required CSV exists, has no duplicate headers and has the required columns
  (extra columns are reported as ignored, never silently shifted);
* no malformed rows (width mismatch) and no blank required values;
* primary IDs are unique (case_id, user_id, audit_id, activity_id, file_id, rule_id);
* enum columns hold known values;
* every timestamp parses into an aware UTC datetime;
* every manifest path resolves inside dataset/evidence/ and exists, and every file
  on disk under dataset/evidence/ is listed in the manifest;
* a few cross-table references (audit log users, sample answers vs sample requests,
  output template header).

All problems are collected, then a reconciliation table is produced. Any error
raises PreflightError carrying the full report.
"""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from audit.io.loaders import (
    TABLE_SPECS,
    Dataset,
    LoadError,
    RawTable,
    build_dataset,
    read_raw_table,
    resolve_evidence_path,
)
from audit.timeutil import TimestampError, parse_ts

OUTPUT_HEADER: tuple[str, ...] = ("case_id", "deletion_status", "steps_json")

ENUMS: Mapping[tuple[str, str], frozenset[str]] = MappingProxyType({
    ("deletion_requests", "reported_status"): frozenset({"COMPLETE", "PARTIALLY_COMPLETE", "NOT_STARTED"}),
    ("sample_deletion_requests", "reported_status"): frozenset({"COMPLETE", "PARTIALLY_COMPLETE", "NOT_STARTED"}),
    ("sample_output", "deletion_status"): frozenset({"COMPLETE", "INCOMPLETE", "NOT_APPLICABLE"}),
    ("user_audit_log", "field_name"): frozenset({"email", "email_hash", "phone"}),
    ("system_activity", "reported_result"): frozenset({"SUCCESS", "FAILED", "PARTIAL"}),
    ("system_activity", "event_type"): frozenset({
        "ANONYMIZE_RECORD", "BLOCK_RESTORE", "CHECK_DATA_FLOW", "CHECK_RESTORE_ACCESS",
        "CLASSIFY_REQUEST", "CREATE_EXPORT", "DELETE_RECORD", "DISABLE_DATA_FLOW",
        "INDEX_RECORD", "LINK_RESOURCE_IDENTITY", "REDACT_RECORD", "REFRESH_CACHE",
        "RESTORE_BACKUP", "RETAIN_RECORD", "SEND_EMAIL", "SYNC_RECORD", "UPDATE_RECORD",
    }),
    ("deletion_rules", "required_action"): frozenset({"DELETE", "REDACT", "ANONYMIZE", "RETAIN"}),
})

EVIDENCE_SUBDIR = "evidence"


class PreflightError(RuntimeError):
    def __init__(self, report: "PreflightReport"):
        self.report = report
        super().__init__(
            f"preflight failed with {len(report.errors)} error(s):\n"
            + "\n".join(f"  - {e}" for e in report.errors)
        )


@dataclass(frozen=True)
class TableReconciliation:
    table: str
    filename: str
    rows_on_disk: int  # data records read by the CSV parser
    rows_malformed: int
    rows_loaded: int  # typed objects produced
    ignored_columns: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.rows_malformed == 0 and self.rows_on_disk == self.rows_loaded


@dataclass(frozen=True)
class ManifestReconciliation:
    manifest_entries: int
    files_on_disk: int
    matched: int
    missing_on_disk: tuple[str, ...]  # manifest paths that do not exist
    unlisted_on_disk: tuple[str, ...]  # files on disk with no manifest row
    outside_evidence_dir: tuple[str, ...]  # manifest paths escaping dataset/evidence

    @property
    def ok(self) -> bool:
        return (
            not self.missing_on_disk
            and not self.unlisted_on_disk
            and not self.outside_evidence_dir
            and self.matched == self.manifest_entries == self.files_on_disk
        )


@dataclass(frozen=True)
class PreflightReport:
    tables: tuple[TableReconciliation, ...]
    manifest: ManifestReconciliation | None
    errors: tuple[str, ...]
    dataset: Dataset | None

    @property
    def ok(self) -> bool:
        return not self.errors


# --------------------------------------------------------------------------
# Individual checks (each returns a list of error strings)
# --------------------------------------------------------------------------


def check_columns(raw: RawTable, required: tuple[str, ...]) -> list[str]:
    errors = []
    dupes = sorted(col for col, n in Counter(raw.header).items() if n > 1)
    if dupes:
        errors.append(f"{raw.name}: duplicate header column(s) {dupes}")
    missing = [col for col in required if col not in raw.header]
    if missing:
        errors.append(f"{raw.name}: missing required column(s) {missing}")
    return errors


def check_malformed(raw: RawTable) -> list[str]:
    return [
        f"{raw.name} row {row_no}: has {width} field(s), header has {len(raw.header)}"
        for row_no, width in raw.malformed_rows
    ]


def check_blanks(raw: RawTable, required: tuple[str, ...], nullable: tuple[str, ...]) -> list[str]:
    errors = []
    for row_no, row in enumerate(raw.rows, start=1):
        for col in required:
            if col in nullable or col not in row:
                continue
            if not row[col].strip():
                errors.append(f"{raw.name} row {row_no}: blank required value in {col!r}")
    return errors


def check_duplicate_ids(raw: RawTable, key: str | None) -> list[str]:
    if key is None or key not in raw.header:
        return []
    counts = Counter(row[key].strip() for row in raw.rows)
    return [f"{raw.name}: duplicate {key} {value!r} ({n} rows)" for value, n in sorted(counts.items()) if n > 1]


def check_enums(raw: RawTable) -> list[str]:
    errors = []
    for (table, col), allowed in sorted(ENUMS.items()):
        if table != raw.name or col not in raw.header:
            continue
        for row_no, row in enumerate(raw.rows, start=1):
            value = row[col].strip()
            if value not in allowed:
                errors.append(f"{raw.name} row {row_no}: {col}={value!r} not in {sorted(allowed)}")
    return errors


def check_timestamps(raw: RawTable, columns: tuple[str, ...]) -> list[str]:
    errors = []
    for row_no, row in enumerate(raw.rows, start=1):
        for col in columns:
            if col not in row:
                continue
            try:
                parse_ts(row[col])
            except TimestampError as exc:
                errors.append(f"{raw.name} row {row_no}: {col}: {exc}")
    return errors


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def reconcile_manifest(root: Path, manifest: RawTable) -> tuple[ManifestReconciliation, list[str]]:
    """Compare manifest paths with the files actually present under dataset/evidence/."""
    evidence_dir = (root / EVIDENCE_SUBDIR).resolve()
    errors: list[str] = []
    disk_files = (
        sorted(p.resolve() for p in evidence_dir.rglob("*") if p.is_file()) if evidence_dir.is_dir() else []
    )
    if not evidence_dir.is_dir():
        errors.append(f"evidence_files: evidence directory not found: {evidence_dir}")

    listed: dict[Path, str] = {}
    missing: list[str] = []
    outside: list[str] = []
    for row in manifest.rows:
        rel = row.get("file_path", "").strip()
        file_id = row.get("file_id", "").strip()
        resolved = resolve_evidence_path(root, rel)
        if not _is_within(resolved, evidence_dir):
            outside.append(rel)
            errors.append(f"evidence_files {file_id}: path escapes dataset/evidence/: {rel!r}")
            continue
        if resolved in listed:
            errors.append(f"evidence_files {file_id}: path {rel!r} already listed by {listed[resolved]}")
            continue
        listed[resolved] = file_id
        if not resolved.is_file():
            missing.append(rel)
            errors.append(f"evidence_files {file_id}: file not found on disk: {rel!r}")

    disk_set = set(disk_files)
    unlisted = sorted(p.relative_to(root.resolve()).as_posix() for p in disk_files if p not in listed)
    errors.extend(f"evidence_files: file on disk is not in the manifest: {u!r}" for u in unlisted)
    matched = sum(1 for p in listed if p in disk_set)
    return (
        ManifestReconciliation(
            manifest_entries=len(manifest.rows),
            files_on_disk=len(disk_files),
            matched=matched,
            missing_on_disk=tuple(sorted(missing)),
            unlisted_on_disk=tuple(unlisted),
            outside_evidence_dir=tuple(sorted(outside)),
        ),
        errors,
    )


def check_cross_references(raw: Mapping[str, RawTable]) -> list[str]:
    errors = []
    users = {r["user_id"].strip() for r in raw["user_identities"].rows}
    for row_no, row in enumerate(raw["user_audit_log"].rows, start=1):
        if row["user_id"].strip() not in users:
            errors.append(f"user_audit_log row {row_no}: unknown user_id {row['user_id']!r}")

    sample_cases = {r["case_id"].strip() for r in raw["sample_deletion_requests"].rows}
    answer_cases = {r["case_id"].strip() for r in raw["sample_output"].rows}
    for c in sorted(sample_cases - answer_cases):
        errors.append(f"sample_output: no answer for sample case {c!r}")
    for c in sorted(answer_cases - sample_cases):
        errors.append(f"sample_output: answer for unknown sample case {c!r}")

    eval_cases = {r["case_id"].strip() for r in raw["deletion_requests"].rows}
    for c in sorted(eval_cases & sample_cases):
        errors.append(f"deletion_requests: case_id {c!r} also appears in sample_deletion_requests")

    header = raw["output_template"].header
    if header != OUTPUT_HEADER:
        errors.append(f"output.csv template: header {list(header)} != {list(OUTPUT_HEADER)}")
    if raw["output_template"].rows:
        errors.append(f"output.csv template: expected header only, found {len(raw['output_template'].rows)} row(s)")
    return errors


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def preflight(dataset_dir: Path, *, raise_on_error: bool = True) -> PreflightReport:
    root = Path(dataset_dir).resolve()
    errors: list[str] = []
    raw: dict[str, RawTable] = {}

    for name, spec in sorted(TABLE_SPECS.items()):
        try:
            table = read_raw_table(root / spec.filename, name)
        except LoadError as exc:
            errors.append(str(exc))
            continue
        raw[name] = table
        errors += check_columns(table, spec.columns)
        errors += check_malformed(table)
        if all(col in table.header for col in spec.columns):
            errors += check_blanks(table, spec.columns, spec.nullable_columns)
            errors += check_duplicate_ids(table, spec.primary_key)
            errors += check_enums(table)
            errors += check_timestamps(table, spec.timestamp_columns)

    manifest = None
    if "evidence_files" in raw and "file_path" in raw["evidence_files"].header:
        manifest, manifest_errors = reconcile_manifest(root, raw["evidence_files"])
        errors += manifest_errors

    structural_ok = not errors and len(raw) == len(TABLE_SPECS)
    if structural_ok:
        errors += check_cross_references(raw)

    dataset = None
    if not errors:
        try:
            dataset = build_dataset(root, raw)
        except LoadError as exc:
            errors.append(str(exc))

    tables = tuple(
        TableReconciliation(
            table=name,
            filename=TABLE_SPECS[name].filename,
            rows_on_disk=len(t.rows) + len(t.malformed_rows),
            rows_malformed=len(t.malformed_rows),
            rows_loaded=_loaded_count(dataset, name),
            ignored_columns=tuple(c for c in t.header if c not in TABLE_SPECS[name].columns),
        )
        for name, t in sorted(raw.items())
    )
    if dataset is not None:
        for t in tables:
            if not t.ok:
                errors.append(f"{t.table}: reconciliation mismatch on_disk={t.rows_on_disk} loaded={t.rows_loaded}")
        if manifest is not None and len(dataset.evidence_files) != manifest.manifest_entries:
            errors.append("evidence_files: typed manifest count differs from manifest rows")

    report = PreflightReport(tables=tables, manifest=manifest, errors=tuple(errors), dataset=dataset if not errors else None)
    if errors and raise_on_error:
        raise PreflightError(report)
    return report


def _loaded_count(dataset: Dataset | None, name: str) -> int:
    if dataset is None:
        return 0
    if name == "output_template":
        return 0  # header-only template; no data rows expected
    return len(getattr(dataset, name))


def format_reconciliation(report: PreflightReport) -> str:
    lines = ["Preflight reconciliation", ""]
    lines.append(f"{'table':<26}{'file':<32}{'on_disk':>8}{'malformed':>10}{'loaded':>8}  status")
    for t in report.tables:
        if report.dataset is None:
            status = "MALFORMED" if t.rows_malformed else "NOT LOADED"
        else:
            status = "OK" if t.ok else "MISMATCH"
        lines.append(
            f"{t.table:<26}{t.filename:<32}{t.rows_on_disk:>8}{t.rows_malformed:>10}{t.rows_loaded:>8}  {status}"
        )
        if t.ignored_columns:
            lines.append(f"{'':<26}ignored extra columns: {list(t.ignored_columns)}")
    if report.manifest is not None:
        m = report.manifest
        lines += [
            "",
            "Evidence manifest vs disk",
            f"  manifest entries      {m.manifest_entries}",
            f"  files on disk         {m.files_on_disk}",
            f"  matched               {m.matched}",
            f"  missing on disk       {len(m.missing_on_disk)}",
            f"  unlisted on disk      {len(m.unlisted_on_disk)}",
            f"  outside evidence dir  {len(m.outside_evidence_dir)}",
            f"  status                {'OK' if m.ok else 'MISMATCH'}",
        ]
    lines += ["", f"Result: {'PASS' if report.ok else 'FAIL'} ({len(report.errors)} error(s))"]
    lines += [f"  - {e}" for e in report.errors]
    return "\n".join(lines)


def run_cli(dataset_dir: Path) -> int:
    report = preflight(dataset_dir, raise_on_error=False)
    print(format_reconciliation(report))
    return 0 if report.ok else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(run_cli(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset")))
