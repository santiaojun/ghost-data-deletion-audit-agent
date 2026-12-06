"""Typed, read-only loading of the participant CSVs under ``dataset/``.

Each CSV row becomes a frozen dataclass; each table becomes a tuple, so the
loaded dataset cannot be mutated after construction. Emails are normalized
with ``strip().lower()`` while the original string is kept alongside.

This module only converts data. Structural checks (required columns,
duplicate IDs, enums, manifest/disk reconciliation) live in
``audit.io.validators``; call ``validators.preflight`` before trusting a load.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from audit.timeutil import parse_ts


class LoadError(ValueError):
    """Raised when a CSV cannot be read or a row cannot be converted."""


# --------------------------------------------------------------------------
# Table specifications
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TableSpec:
    name: str
    filename: str
    columns: tuple[str, ...]  # required columns, in contract order
    primary_key: str | None
    timestamp_columns: tuple[str, ...] = ()
    nullable_columns: tuple[str, ...] = ()


TABLE_SPECS: Mapping[str, TableSpec] = MappingProxyType(
    {
        spec.name: spec
        for spec in (
            TableSpec(
                "deletion_requests",
                "deletion_requests.csv",
                ("case_id", "email", "requested_at", "reported_status", "reported_at", "audit_at", "request_text"),
                "case_id",
                ("requested_at", "reported_at", "audit_at"),
            ),
            TableSpec(
                "sample_deletion_requests",
                "sample_deletion_requests.csv",
                ("case_id", "email", "requested_at", "reported_status", "reported_at", "audit_at", "request_text"),
                "case_id",
                ("requested_at", "reported_at", "audit_at"),
            ),
            TableSpec(
                "sample_output",
                "sample_output.csv",
                ("case_id", "deletion_status", "steps_json"),
                "case_id",
            ),
            TableSpec(
                "user_identities",
                "user_identities.csv",
                ("user_id", "name", "email", "phone", "email_hash", "updated_at"),
                "user_id",
                ("updated_at",),
            ),
            TableSpec(
                "user_audit_log",
                "user_audit_log.csv",
                ("audit_id", "user_id", "event_time", "field_name", "old_value", "new_value"),
                "audit_id",
                ("event_time",),
                # A first-time value assignment may legitimately have no old value.
                ("old_value",),
            ),
            TableSpec(
                "system_activity",
                "system_activity.csv",
                ("activity_id", "event_time", "event_type", "source_system", "target_system",
                 "resource_id", "reported_result", "details"),
                "activity_id",
                ("event_time",),
            ),
            TableSpec(
                "deletion_rules",
                "deletion_rules.csv",
                ("rule_id", "data_category", "condition", "required_action"),
                "rule_id",
            ),
            TableSpec(
                "evidence_files",
                "evidence_files.csv",
                ("file_id", "file_path", "origin", "captured_at"),
                "file_id",
                ("captured_at",),
            ),
            TableSpec(
                "output_template",
                "output.csv",
                ("case_id", "deletion_status", "steps_json"),
                None,
            ),
        )
    }
)


# --------------------------------------------------------------------------
# Raw CSV access
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RawTable:
    """CSV contents before typing. ``rows`` are header->value mappings."""

    name: str
    path: Path
    header: tuple[str, ...]
    rows: tuple[Mapping[str, str], ...]
    # (1-based data row number, field count) for rows whose width != header width
    malformed_rows: tuple[tuple[int, int], ...]


def read_raw_table(path: Path, name: str) -> RawTable:
    """Read a CSV file (UTF-8, optional BOM, any newline style)."""
    if not path.is_file():
        raise LoadError(f"{name}: file not found: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            records = list(csv.reader(handle))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise LoadError(f"{name}: cannot read {path}: {exc}") from exc
    if not records:
        raise LoadError(f"{name}: empty file (no header): {path}")
    header = tuple(col.strip() for col in records[0])
    rows: list[Mapping[str, str]] = []
    malformed: list[tuple[int, int]] = []
    for row_no, record in enumerate(records[1:], start=1):
        if not record:  # csv yields [] for a fully blank line
            malformed.append((row_no, 0))
            continue
        if len(record) != len(header):
            malformed.append((row_no, len(record)))
            continue
        rows.append(MappingProxyType(dict(zip(header, record))))
    return RawTable(name, path, header, tuple(rows), tuple(malformed))


# --------------------------------------------------------------------------
# Typed records
# --------------------------------------------------------------------------


def normalize_email(value: str) -> str:
    """Canonical email form used for every identity comparison."""
    return value.strip().lower()


@dataclass(frozen=True)
class DeletionRequest:
    case_id: str
    email_raw: str
    email: str  # normalized
    requested_at: datetime
    reported_status: str  # workflow claim; diagnostics only, see audit.context
    reported_at: datetime
    audit_at: datetime
    request_text: str


@dataclass(frozen=True)
class UserIdentity:
    user_id: str
    name: str
    email_raw: str
    email: str  # normalized
    phone: str
    email_hash: str
    updated_at: datetime


@dataclass(frozen=True)
class AuditLogEntry:
    audit_id: str
    user_id: str
    event_time: datetime
    field_name: str
    old_value: str
    new_value: str
    # Emails are normalized; other fields are only stripped.
    old_value_norm: str
    new_value_norm: str


@dataclass(frozen=True)
class ActivityEvent:
    activity_id: str
    event_time: datetime
    event_type: str
    source_system: str
    target_system: str
    resource_id: str
    reported_result: str  # claim, never proof of state
    details: str


@dataclass(frozen=True)
class DeletionRule:
    rule_id: str
    data_category: str
    condition: str
    required_action: str


@dataclass(frozen=True)
class EvidenceFile:
    file_id: str
    file_path: str  # as written in the manifest, relative to dataset/
    origin: str
    captured_at: datetime
    abs_path: Path  # resolved absolute path


@dataclass(frozen=True)
class SampleAnswer:
    """Public sample answer. Used by evaluation only, never by predictions."""

    case_id: str
    deletion_status: str
    steps_json: str


@dataclass(frozen=True)
class Dataset:
    root: Path
    deletion_requests: tuple[DeletionRequest, ...]
    sample_deletion_requests: tuple[DeletionRequest, ...]
    sample_output: tuple[SampleAnswer, ...]
    user_identities: tuple[UserIdentity, ...]
    user_audit_log: tuple[AuditLogEntry, ...]
    system_activity: tuple[ActivityEvent, ...]
    deletion_rules: tuple[DeletionRule, ...]
    evidence_files: tuple[EvidenceFile, ...]
    output_template_header: tuple[str, ...]


# --------------------------------------------------------------------------
# Row converters
# --------------------------------------------------------------------------


def _ts(row: Mapping[str, str], col: str, where: str) -> datetime:
    try:
        return parse_ts(row[col])
    except ValueError as exc:
        raise LoadError(f"{where}: column {col!r}: {exc}") from exc


def _request(row: Mapping[str, str], where: str) -> DeletionRequest:
    return DeletionRequest(
        case_id=row["case_id"].strip(),
        email_raw=row["email"],
        email=normalize_email(row["email"]),
        requested_at=_ts(row, "requested_at", where),
        reported_status=row["reported_status"].strip(),
        reported_at=_ts(row, "reported_at", where),
        audit_at=_ts(row, "audit_at", where),
        request_text=row["request_text"],
    )


def _identity(row: Mapping[str, str], where: str) -> UserIdentity:
    return UserIdentity(
        user_id=row["user_id"].strip(),
        name=row["name"],
        email_raw=row["email"],
        email=normalize_email(row["email"]),
        phone=row["phone"].strip(),
        email_hash=row["email_hash"].strip().lower(),
        updated_at=_ts(row, "updated_at", where),
    )


def _audit(row: Mapping[str, str], where: str) -> AuditLogEntry:
    field = row["field_name"].strip()
    norm = normalize_email if field == "email" else str.strip
    return AuditLogEntry(
        audit_id=row["audit_id"].strip(),
        user_id=row["user_id"].strip(),
        event_time=_ts(row, "event_time", where),
        field_name=field,
        old_value=row["old_value"],
        new_value=row["new_value"],
        old_value_norm=norm(row["old_value"]),
        new_value_norm=norm(row["new_value"]),
    )


def _activity(row: Mapping[str, str], where: str) -> ActivityEvent:
    return ActivityEvent(
        activity_id=row["activity_id"].strip(),
        event_time=_ts(row, "event_time", where),
        event_type=row["event_type"].strip(),
        source_system=row["source_system"].strip(),
        target_system=row["target_system"].strip(),
        resource_id=row["resource_id"].strip(),
        reported_result=row["reported_result"].strip(),
        details=row["details"],
    )


def _rule(row: Mapping[str, str], where: str) -> DeletionRule:
    return DeletionRule(
        rule_id=row["rule_id"].strip(),
        data_category=row["data_category"].strip(),
        condition=row["condition"].strip(),
        required_action=row["required_action"].strip(),
    )


def _sample_answer(row: Mapping[str, str], where: str) -> SampleAnswer:
    return SampleAnswer(
        case_id=row["case_id"].strip(),
        deletion_status=row["deletion_status"].strip(),
        steps_json=row["steps_json"],
    )


def resolve_evidence_path(root: Path, manifest_path: str) -> Path:
    """Resolve a manifest path (relative to dataset/) to an absolute path."""
    return (root / manifest_path.strip()).resolve()


def _make_evidence(root: Path):
    def convert(row: Mapping[str, str], where: str) -> EvidenceFile:
        return EvidenceFile(
            file_id=row["file_id"].strip(),
            file_path=row["file_path"].strip(),
            origin=row["origin"].strip(),
            captured_at=_ts(row, "captured_at", where),
            abs_path=resolve_evidence_path(root, row["file_path"]),
        )

    return convert


def _convert(raw: RawTable, converter) -> tuple:
    out = []
    for row_no, row in enumerate(raw.rows, start=1):
        out.append(converter(row, f"{raw.name} row {row_no}"))
    return tuple(out)


def load_raw_tables(root: Path) -> Mapping[str, RawTable]:
    """Read every table in TABLE_SPECS from ``root`` (the dataset/ directory)."""
    root = Path(root).resolve()
    return MappingProxyType(
        {name: read_raw_table(root / spec.filename, name) for name, spec in sorted(TABLE_SPECS.items())}
    )


def build_dataset(root: Path, raw: Mapping[str, RawTable]) -> Dataset:
    """Convert raw tables into the typed, frozen Dataset."""
    root = Path(root).resolve()
    return Dataset(
        root=root,
        deletion_requests=_convert(raw["deletion_requests"], _request),
        sample_deletion_requests=_convert(raw["sample_deletion_requests"], _request),
        sample_output=_convert(raw["sample_output"], _sample_answer),
        user_identities=_convert(raw["user_identities"], _identity),
        user_audit_log=_convert(raw["user_audit_log"], _audit),
        system_activity=_convert(raw["system_activity"], _activity),
        deletion_rules=_convert(raw["deletion_rules"], _rule),
        evidence_files=_convert(raw["evidence_files"], _make_evidence(root)),
        output_template_header=raw["output_template"].header,
    )


def load_dataset(root: Path) -> Dataset:
    """Read and type every table. Does not validate; prefer validators.preflight."""
    return build_dataset(root, load_raw_tables(root))
