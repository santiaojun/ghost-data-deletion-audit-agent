"""SQL snapshot evidence (SQLite-compatible dumps).

Each dump runs in its own in-memory sqlite3 connection with an authorizer
that refuses ATTACH, so a dump can neither reach the filesystem nor another
dump. Three schema families are recognised from the schema itself, not the
file name:

* inventory: has ``snapshot_scope(origin_system, captured_at)`` and typed
  per-collection tables. Coverage is WIDE and only for systems in scope.
* replica: tables with ``(resource_id, origin_system, collection_name,
  record_json, updated_at)``; one table per copy (primary, read replica,
  regional replicas, reporting, failover). Each table is its own copy.
  Coverage is WIDE (a later dump omitting a resource is not proof, spike
  10.2.1, case_15).
* narrow: typed single-collection tables named ``<collection>_<copy>``.
  These are targeted captures: omission from a copy proves ABSENT in that
  copy (spike 10.2.1, evidence_54 / case_01).
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime

from audit.evidence.model import (
    UNDETERMINED,
    CoverageKind,
    CoverageScope,
    LineageEdge,
    Observation,
    SourceKind,
    canonical_system,
    category_for_collection,
    flatten,
    identifiers_in_fields,
    is_null,
    namespace_system,
    pii_in_fields,
    record_state_hint,
    state_fields_of,
    support_record_category,
    RECORD_STATE_KEYS,
)
from audit.timeutil import parse_ts


class SqlEvidenceError(ValueError):
    pass


_HEADER_CAPTURED = re.compile(r"^--\s*Captured at:\s*(\S+)", re.M)
_HEADER_TOPOLOGY = re.compile(r"^--\s*Database topology:\s*(\S+)", re.M)

# Inventory table -> owning system (the inventory names no system per row).
INVENTORY_TABLE_SYSTEM = {
    "customer_profiles": "account_service",
    "customer_search_documents": "search_service",
    "customer_analytics_profiles": "analytics_platform",
    "support_records": "support_platform",
    "customer_exports": "export_service",
    "connector_subscriptions": "integration_service",
    "backup_restore_entries": "backup_service",
    "security_audit_records": "security_service",
}

# Narrow typed collections -> owning system, used when a copy is empty.
NARROW_COLLECTION_SYSTEM = {"customer_profiles": "account_service", "search_documents": "search_service"}

_COPY_SUFFIX = re.compile(r"_(primary|read_replica|failover_replica|reporting_replica|replica_[a-z_]+)$")
_TIME_COLUMNS = ("updated_at", "indexed_at", "observed_at", "recorded_at")


def _deny_attach(action, *_args):
    return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_ATTACH else sqlite3.SQLITE_OK


def load_dump(text: str) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.set_authorizer(_deny_attach)
    try:
        conn.executescript(text)
    except sqlite3.Error as exc:
        conn.close()
        raise SqlEvidenceError(f"sqlite could not load dump: {exc}") from exc
    return conn


def _tables(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]


def _rows(conn: sqlite3.Connection, table: str) -> list[dict]:
    cur = conn.execute(f'SELECT * FROM "{table}" ORDER BY rowid')
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def _columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')]


def _record_time(row: dict, fallback: datetime) -> datetime:
    for col in _TIME_COLUMNS:
        if not is_null(row.get(col)):
            return parse_ts(row[col])
    return fallback


def parse_sql(file_id: str, text: str, manifest_time: datetime):
    """Return (source_kind, observations, coverage, lineage, undecided, units)."""
    header_time = _HEADER_CAPTURED.search(text)
    capture_time = parse_ts(header_time.group(1)) if header_time else manifest_time
    conn = load_dump(text)
    try:
        tables = _tables(conn)
        if "snapshot_scope" in tables:
            return (SourceKind.SQL_INVENTORY,) + _inventory(file_id, conn, tables, manifest_time)
        if tables and all("record_json" in _columns(conn, t) for t in tables):
            return (SourceKind.SQL_REPLICA,) + _replica(file_id, conn, tables, capture_time, manifest_time)
        if tables and all(_COPY_SUFFIX.search(t) for t in tables):
            return (SourceKind.SQL_NARROW,) + _narrow(file_id, conn, tables, capture_time, manifest_time)
        raise SqlEvidenceError(f"unrecognised schema: tables {tables}")
    finally:
        conn.close()


def _observation(file_id, kind, system, copy, collection, rid, category, basis, fields, record_time,
                 manifest_time, locator) -> Observation:
    return Observation(
        source_id=file_id, source_kind=kind, system_id=system, copy=copy, collection=collection,
        resource_id=rid, data_category=category, category_basis=basis,
        identifiers_found=identifiers_in_fields(fields), pii_fields_present=pii_in_fields(fields),
        state_hint=record_state_hint(category, fields),
        state_fields=state_fields_of(fields, RECORD_STATE_KEYS),
        record_time=record_time, manifest_time=manifest_time, locator=locator,
    )


def _inventory(file_id, conn, tables, manifest_time):
    scope = {r["origin_system"]: parse_ts(r["captured_at"]) for r in _rows(conn, "snapshot_scope")}
    observations, coverage, undecided = [], [], []
    units = 0
    for table in tables:
        if table == "snapshot_scope":
            continue
        system = INVENTORY_TABLE_SYSTEM.get(table)
        if system is None:
            raise SqlEvidenceError(f"unknown inventory table {table}")
        rows = _rows(conn, table)
        units += len(rows)
        if system in scope:
            coverage.append(CoverageScope(file_id, system, table, table, CoverageKind.WIDE, scope[system],
                                          manifest_time, frozenset(r["resource_id"] for r in rows)))
        elif rows:
            raise SqlEvidenceError(f"{table} has rows but {system} is not in snapshot_scope")
        for row in rows:
            fields = {k: v for k, v in row.items() if k != "updated_at"}
            if table == "support_records":
                category, basis = support_record_category(fields)
                basis = f"table:support_records; {basis}"
            else:
                category, basis = category_for_collection(table)
                basis = f"table:{table}"
            locator = f"{table} row {row['resource_id']}"
            if category == UNDETERMINED:
                undecided.append(locator)
            observations.append(_observation(
                file_id, SourceKind.SQL_INVENTORY, system, table, table, row["resource_id"], category, basis,
                fields, _record_time(row, scope.get(system, manifest_time)), manifest_time, locator))
    return observations, coverage, [], undecided, units


def _replica(file_id, conn, tables, capture_time, manifest_time):
    observations, coverage, undecided = [], [], []
    units = 0
    for table in tables:
        copy = table[len("customer_data_"):] if table.startswith("customer_data_") else table
        rows = _rows(conn, table)
        units += len(rows)
        groups: dict[tuple[str, str], set[str]] = {}
        for row in rows:
            try:
                record = json.loads(row["record_json"])
            except json.JSONDecodeError as exc:
                raise SqlEvidenceError(f"{table} {row['resource_id']}: bad record_json: {exc}") from exc
            collection = row["collection_name"]
            system = canonical_system(row["resource_id"], row["origin_system"])
            groups.setdefault((system, collection), set()).add(row["resource_id"])
            category, basis = category_for_collection(collection, system)
            locator = f"{table} row {row['resource_id']}"
            if category == UNDETERMINED:
                undecided.append(locator)
            observations.append(_observation(
                file_id, SourceKind.SQL_REPLICA, system, copy, collection, row["resource_id"], category, basis,
                flatten(record), _record_time(row, capture_time), manifest_time, locator))
        for (system, collection), rids in sorted(groups.items()):
            coverage.append(CoverageScope(file_id, system, copy, collection, CoverageKind.WIDE, capture_time,
                                          manifest_time, frozenset(rids)))
    return observations, coverage, [], undecided, units


def _narrow(file_id, conn, tables, capture_time, manifest_time):
    observations, coverage, lineage, undecided = [], [], [], []
    units = 0
    for table in tables:
        m = _COPY_SUFFIX.search(table)
        copy, collection = m.group(1), table[: m.start()]
        category, basis = category_for_collection(collection)
        basis = f"table:{table}; {basis}"
        rows = _rows(conn, table)
        units += len(rows)
        system = NARROW_COLLECTION_SYSTEM.get(collection) or (
            namespace_system(rows[0]["resource_id"]) if rows else "")
        if not system:
            raise SqlEvidenceError(f"cannot determine the system of narrow table {table}")
        coverage.append(CoverageScope(file_id, system, copy, collection, CoverageKind.TARGETED, capture_time,
                                      manifest_time, frozenset(r["resource_id"] for r in rows)))
        for row in rows:
            fields = {k: v for k, v in row.items() if k not in _TIME_COLUMNS}
            locator = f"{table} row {row['resource_id']}"
            if category == UNDETERMINED:
                undecided.append(locator)
            rec_time = _record_time(row, capture_time)
            observations.append(_observation(
                file_id, SourceKind.SQL_NARROW, system, copy, collection, row["resource_id"], category, basis,
                fields, rec_time, manifest_time, locator))
            upstream = row.get("source_resource_id")
            if not is_null(upstream):
                lineage.append(LineageEdge(upstream, row["resource_id"], "source_resource_id", file_id, rec_time,
                                           locator))
    return observations, coverage, lineage, undecided, units
