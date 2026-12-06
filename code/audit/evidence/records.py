"""JSON record evidence (four shapes) and the TXT handover ledger.

Shapes are recognised from structure, never from the file name (the spike
found ``connector_configurations_*.json`` holding profile lookups):

* bundle: ``{exported_at, snapshots:[{captured_at, data_store, collection,
  records}]}``. Each inner snapshot is one copy at its own capture time; an
  explicitly empty ``records`` list proves ABSENT for that copy. The
  ``operational_record_history`` collection holds ledger rows.
* service export: ``{exported_at, service_exports:{system:{list:[...]}}}``,
  per-record ``observed_at``. Only the listed resources are described.
* ledger: ``{exported_at, record_count, records:[{recorded_at, system,
  resource_id, record_type, result, subject_reference}]}``: explicit
  category and state.
* single collection: ``{captured_at, collection, records}``.

The TXT ledger uses the same row semantics as the JSON ledger.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Mapping

from audit.evidence.logs import ledger_state
from audit.evidence.model import (
    UNDETERMINED,
    CONTENT_DECIDED,
    CoverageKind,
    CoverageScope,
    Observation,
    SourceKind,
    StateHint,
    canonical_system,
    category_for_collection,
    flatten,
    identifiers_in_fields,
    pii_in_fields,
    record_state_hint,
    state_fields_of,
    support_record_category,
    RECORD_STATE_KEYS,
)
from audit.timeutil import parse_ts


class RecordEvidenceError(ValueError):
    pass


LEDGER_COLLECTION = "operational_record_history"
NO_DIRECT_IDENTIFIER = "no direct identifier"


def ledger_observation(source_id: str, kind: SourceKind, row: Mapping[str, str], subject_field: str,
                       manifest_time: datetime, locator: str, copy: str) -> Observation:
    """One explicit ledger row: record_type is the category, result is the state."""
    record_type = row["record_type"]
    subject = row.get(subject_field) or ""
    ident = () if subject.strip().lower() == NO_DIRECT_IDENTIFIER else identifiers_in_fields({subject_field: subject})
    state = ledger_state(record_type, row["result"])
    return Observation(
        source_id=source_id, source_kind=kind,
        system_id=canonical_system(row["resource_id"], row["system"]), copy=copy, collection="ledger",
        resource_id=row["resource_id"], data_category=record_type, category_basis="record_type",
        identifiers_found=ident, pii_fields_present=None, state_hint=state,
        state_fields=(("result", row["result"]),),
        record_time=parse_ts(row["recorded_at"]), manifest_time=manifest_time, locator=locator,
    )


def _record_observation(source_id, kind, system, copy, collection, record: Mapping, record_time, manifest_time,
                        locator, list_name: str = "") -> Observation:
    fields = flatten(record)
    fields.pop("observed_at", None)
    rid = record["resource_id"]
    name = list_name or collection
    if name in CONTENT_DECIDED:
        category, basis = support_record_category(fields)
        basis = f"collection:{name}; {basis}"
    else:
        category, basis = category_for_collection(name, system)
    return Observation(
        source_id=source_id, source_kind=kind, system_id=canonical_system(rid, system), copy=copy,
        collection=name, resource_id=rid, data_category=category, category_basis=basis,
        identifiers_found=identifiers_in_fields(fields), pii_fields_present=pii_in_fields(fields),
        state_hint=record_state_hint(category, fields),
        state_fields=state_fields_of(fields, RECORD_STATE_KEYS),
        record_time=record_time, manifest_time=manifest_time, locator=locator,
    )


def parse_json(file_id: str, text: str, manifest_time: datetime):
    """Return (source_kind, observations, coverage, undecided, units)."""
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RecordEvidenceError(f"invalid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise RecordEvidenceError(f"JSON root is {type(doc).__name__}, expected object")
    if isinstance(doc.get("snapshots"), list):
        return (SourceKind.JSON_BUNDLE,) + _bundle(file_id, doc, manifest_time)
    if isinstance(doc.get("service_exports"), dict):
        return (SourceKind.JSON_SERVICE_EXPORT,) + _service_export(file_id, doc, manifest_time)
    records = doc.get("records")
    if isinstance(records, list) and "record_count" in doc:
        return (SourceKind.JSON_LEDGER,) + _ledger(file_id, doc, manifest_time)
    if isinstance(records, list) and "collection" in doc and "captured_at" in doc:
        return (SourceKind.JSON_COLLECTION,) + _collection(file_id, doc, manifest_time)
    raise RecordEvidenceError(f"unrecognised JSON shape with keys {sorted(doc)}")


def _undecided(observations) -> list[str]:
    return [o.locator for o in observations if o.data_category == UNDETERMINED]


def _bundle(file_id, doc, manifest_time):
    observations, coverage = [], []
    units = 0
    for i, snap in enumerate(doc["snapshots"]):
        captured = parse_ts(snap["captured_at"])
        store, collection, records = snap["data_store"], snap["collection"], snap["records"]
        units += len(records)
        if collection == LEDGER_COLLECTION:
            for j, row in enumerate(records):
                observations.append(ledger_observation(
                    file_id, SourceKind.JSON_BUNDLE, row, "lookup_value", manifest_time,
                    f"snapshots[{i}] {store}/{collection} records[{j}]", copy=store))
            continue
        system = canonical_system(records[0]["resource_id"], store) if records else store
        kind = CoverageKind.EMPTY_COLLECTION if not records else CoverageKind.WIDE
        coverage.append(CoverageScope(file_id, system, collection, collection, kind, captured, manifest_time,
                                      frozenset(r["resource_id"] for r in records)))
        for j, rec in enumerate(records):
            observations.append(_record_observation(
                file_id, SourceKind.JSON_BUNDLE, store, collection, collection, rec, captured, manifest_time,
                f"snapshots[{i}] {store}/{collection} records[{j}] {rec['resource_id']}"))
    return observations, coverage, _undecided(observations), units


def _service_export(file_id, doc, manifest_time):
    observations, coverage = [], []
    fallback = parse_ts(doc["exported_at"]) if doc.get("exported_at") else manifest_time
    units = 0
    for system in sorted(doc["service_exports"]):
        for list_name in sorted(doc["service_exports"][system]):
            items = doc["service_exports"][system][list_name]
            units += len(items)
            for j, item in enumerate(items):
                when = parse_ts(item["observed_at"]) if item.get("observed_at") else fallback
                locator = f"service_exports.{system}.{list_name}[{j}] {item['resource_id']}"
                if list_name == "index_queries":
                    observations.extend(_index_query(file_id, system, item, when, manifest_time, locator))
                elif list_name == "profile_lookups":
                    observations.append(_profile_lookup(file_id, system, item, when, manifest_time, locator))
                else:
                    observations.append(_record_observation(
                        file_id, SourceKind.JSON_SERVICE_EXPORT, system, list_name, list_name, item, when,
                        manifest_time, locator, list_name=list_name))
            coverage.append(CoverageScope(
                file_id, system, list_name, list_name, CoverageKind.LISTED_ONLY, fallback, manifest_time,
                frozenset(it["resource_id"] for it in items)))
    return observations, coverage, _undecided(observations), units


def _profile_lookup(file_id, system, item, when, manifest_time, locator) -> Observation:
    profile = item.get("profile") or {}
    status = item.get("status_code")
    state = StateHint.ABSENT if status == 404 else StateHint.PRESENT if status == 200 else None
    fields = flatten(profile)
    category, basis = category_for_collection("profile_lookups")
    return Observation(
        source_id=file_id, source_kind=SourceKind.JSON_SERVICE_EXPORT,
        system_id=canonical_system(item["resource_id"], system), copy="profile_lookups",
        collection="profile_lookups", resource_id=item["resource_id"], data_category=category,
        category_basis=basis, identifiers_found=identifiers_in_fields(fields),
        pii_fields_present=pii_in_fields(fields) if state is StateHint.PRESENT else None,
        state_hint=state, state_fields=(("status_code", str(status)),),
        record_time=when, manifest_time=manifest_time, locator=locator,
    )


def _index_query(file_id, system, item, when, manifest_time, locator) -> list[Observation]:
    """A query names a resource; hits describe it. total=0 proves the query's resource ABSENT."""
    hits = item.get("hits") or {}
    docs = hits.get("documents") or []
    category, basis = category_for_collection("index_queries")
    query_ident = identifiers_in_fields({"query": item.get("query", "")})
    out: list[Observation] = []
    rid = item["resource_id"]
    if not docs:
        out.append(Observation(
            source_id=file_id, source_kind=SourceKind.JSON_SERVICE_EXPORT, system_id=canonical_system(rid, system),
            copy="index_queries", collection="index_queries", resource_id=rid, data_category=category,
            category_basis=basis, identifiers_found=query_ident, pii_fields_present=None,
            state_hint=StateHint.ABSENT if hits.get("total") == 0 else None,
            state_fields=(("total", str(hits.get("total"))),), record_time=when, manifest_time=manifest_time,
            locator=locator,
        ))
        return out
    for k, document in enumerate(docs):
        fields = flatten(document)
        doc_rid = document.get("resource_id") or rid
        ident = identifiers_in_fields(fields) + (query_ident if doc_rid == rid else ())
        out.append(Observation(
            source_id=file_id, source_kind=SourceKind.JSON_SERVICE_EXPORT, system_id=canonical_system(doc_rid, system),
            copy="index_queries", collection="index_queries", resource_id=doc_rid, data_category=category,
            category_basis=basis, identifiers_found=tuple(sorted(set(ident))), pii_fields_present=pii_in_fields(fields),
            state_hint=StateHint.PRESENT, state_fields=(("total", str(hits.get("total"))),),
            record_time=when, manifest_time=manifest_time, locator=f"{locator} hits[{k}]",
        ))
    return out


def _ledger(file_id, doc, manifest_time):
    records = doc["records"]
    if doc.get("record_count") is not None and doc["record_count"] != len(records):
        raise RecordEvidenceError(f"record_count {doc['record_count']} != {len(records)} records")
    origin = doc.get("origin", "ledger")
    observations = [
        ledger_observation(file_id, SourceKind.JSON_LEDGER, row, "subject_reference", manifest_time,
                           f"records[{j}] {row['resource_id']}", copy=origin)
        for j, row in enumerate(records)
    ]
    coverage = [CoverageScope(file_id, origin, origin, "ledger", CoverageKind.LISTED_ONLY,
                              parse_ts(doc["exported_at"]) if doc.get("exported_at") else manifest_time,
                              manifest_time, frozenset(r["resource_id"] for r in records))]
    return observations, coverage, _undecided(observations), len(records)


def _collection(file_id, doc, manifest_time):
    captured = parse_ts(doc["captured_at"])
    collection = doc["collection"]
    records = doc["records"]
    observations = [
        _record_observation(file_id, SourceKind.JSON_COLLECTION, doc.get("source", ""), collection, collection,
                            rec, captured, manifest_time, f"records[{j}] {rec['resource_id']}")
        for j, rec in enumerate(records)
    ]
    system = observations[0].system_id if observations else doc.get("source", "")
    kind = CoverageKind.EMPTY_COLLECTION if not records else CoverageKind.WIDE
    coverage = [CoverageScope(file_id, system, collection, collection, kind, captured, manifest_time,
                              frozenset(r["resource_id"] for r in records))]
    return observations, coverage, _undecided(observations), len(records)


# --------------------------------------------------------------------------
# TXT ledger
# --------------------------------------------------------------------------

_TXT_SNAPSHOT = re.compile(r"^Snapshot:\s*(\S+)\s*$", re.M)
_TXT_ROW = re.compile(
    r"^\s*-\s*(?P<recorded_at>\S+)\s*\|\s*(?P<system>[\w-]+)\s*\|\s*(?P<resource_id>\w+)\s*\|\s*"
    r"(?P<record_type>[A-Z_]+)\s*\|\s*(?P<result>[A-Z_]+)\s*\|\s*(?P<subject_reference>.*?)\s*$"
)


def parse_txt(file_id: str, text: str, manifest_time: datetime):
    """Return (source_kind, observations, coverage, line_status, units)."""
    snap = _TXT_SNAPSHOT.search(text)
    captured = parse_ts(snap.group(1)) if snap else manifest_time
    observations, line_status = [], []
    for n, line in enumerate(text.splitlines(), start=1):
        m = _TXT_ROW.match(line)
        if m:
            row = m.groupdict()
            observations.append(ledger_observation(file_id, SourceKind.TXT_LEDGER, row, "subject_reference",
                                                   manifest_time, f"line {n} {row['resource_id']}", copy="handover"))
            line_status.append((n, "PARSED"))
        elif not line.strip():
            line_status.append((n, "IGNORED(blank)"))
        elif "|" in line:
            raise RecordEvidenceError(f"line {n}: pipe-delimited line does not match the ledger row format")
        else:
            line_status.append((n, "IGNORED(heading or prose)"))
    if not observations:
        raise RecordEvidenceError("no ledger rows found")
    coverage = [CoverageScope(file_id, "handover", "handover", "ledger", CoverageKind.LISTED_ONLY, captured,
                              manifest_time, frozenset(o.resource_id for o in observations))]
    return SourceKind.TXT_LEDGER, observations, coverage, line_status, len(observations)
