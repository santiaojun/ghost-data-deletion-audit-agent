"""Log evidence: seven line dialects, one logical schema.

Stage 1 (``parse_line``) turns a raw line into a ``LogLine``: timestamp,
dialect, level, service, trace key, event name and a flat field dict. Each
dialect has its own regex and a unit test on a real line, because the spike
lost two probe parsers to silent regex mistakes.

Stage 2 (``log_observations``) groups lines by trace key, joins ``*_started``
lines (which carry the subject lookup key) with ``*_completed`` lines (which
carry the resource and its state) and emits observations. Attribution and
state stay separate: the joined subject link is an attribution-only
observation, the completed line is a state observation.

Every line ends PARSED (it contributed to at least one observation) or
IGNORED with a reason; nothing is dropped silently.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Mapping

from audit.evidence.model import (
    Observation,
    SourceKind,
    StateHint,
    canonical_system,
    category_for_event,
    identifiers_in_fields,
    pii_in_fields,
)
from audit.timeutil import TimestampError, parse_ts

_TS = r"(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2}))"

# (dialect name, compiled regex). Order matters only between the two
# key=value dialects: the ledger dialect starts with a bare level token.
DIALECTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("json", re.compile(_TS + r" (?P<json>\{.*\})$")),
    ("bracket", re.compile(_TS + r" \[(?P<level>\w+)\] \[(?P<service>[^\]]+)\] \[(?P<trace>[^\]]+)\] "
                                 r"(?P<event>\w+):\s*(?P<kv>.*)$")),
    ("pipe", re.compile(_TS + r" \| (?P<level>\w+) \| (?P<service>\S+) \| (?P<trace>\S+) \| "
                              r"(?P<event>\w+) \|\s*(?P<kv>.*)$")),
    ("syslog", re.compile(_TS + r" <\d+>\d+ (?P<node>\S+) (?P<service>\S+) (?P<trace>\S+) - - (?P<kv>.*)$")),
    ("cloud", re.compile(_TS + r" requestId=(?P<trace>\S+) level=(?P<level>\w+) function=(?P<service>\S+) "
                               r"message=\"(?P<msg>.*)\"$")),
    ("ledger", re.compile(_TS + r" (?P<level>[A-Z]+) (?P<kv>service=.*)$")),
    ("kv", re.compile(_TS + r" (?P<kv>level=.*)$")),
)

_KV = re.compile(r'(?P<k>[A-Za-z_][\w.]*)=(?P<v>"(?:\\.|[^"\\])*"|\S*)')

# Events that never carry subject, resource or state information.
NOISE_EVENTS = frozenset({
    "batch_started", "cache_lookup", "cache_refresh", "certificate_checked", "checkpoint_saved",
    "connection_acquired", "connection_pool_pressure", "consumer_lag", "delivery_abandoned",
    "dependency_recovered", "dependency_retry", "disk_latency", "export_completed", "export_started",
    "flag_snapshot_loaded", "lease_extended", "lease_renewed", "pool_sample", "properties_reloaded",
    "slow_call_rate", "telemetry_flushed", "thumbnail_failed", "timer_tick",
})

# Fields on a started line that name the subject being looked up.
LOOKUP_KEYS = ("lookup_key", "match_key", "subject_key", "subject_ref", "scan_key", "owner_key")


def parse_kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in _KV.finditer(text):
        value = m.group("v")
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = re.sub(r'\\(.)', r"\1", value[1:-1])
        out[m.group("k")] = value
    return out


@dataclass(frozen=True)
class LogLine:
    line_no: int
    raw: str
    dialect: str  # one of DIALECTS names, or "" when unrecognized
    ts: datetime | None
    level: str
    service: str
    trace: str
    event: str
    fields: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    error: str = ""


def parse_line(line_no: int, raw: str) -> LogLine:
    text = raw.rstrip("\r\n")
    for name, pattern in DIALECTS:
        m = pattern.match(text)
        if m is None:
            continue
        g = m.groupdict()
        try:
            ts = parse_ts(g["ts"])
        except TimestampError as exc:
            return LogLine(line_no, text, name, None, "", "", "", "", error=f"bad timestamp: {exc}")
        if name == "json":
            try:
                obj = json.loads(g["json"])
            except json.JSONDecodeError as exc:
                return LogLine(line_no, text, name, ts, "", "", "", "", error=f"bad json: {exc}")
            fields = {k: _scalar(v) for k, v in obj.items()}
            level, service = fields.pop("severity", ""), fields.get("service", "")
            trace, event = fields.get("trace_id", ""), fields.pop("event", "")
        elif name == "cloud":
            fields = parse_kv(g["msg"].replace('\\"', '"'))
            level, service, trace, event = g["level"], g["service"], g["trace"], fields.pop("event", "")
        elif name in ("bracket", "pipe"):
            fields = parse_kv(g["kv"])
            level, service, trace, event = g["level"], g["service"], g["trace"], g["event"]
        elif name == "syslog":
            fields = parse_kv(g["kv"])
            level, service, trace, event = fields.pop("level", ""), g["service"], g["trace"], fields.pop("event", "")
        else:  # kv, ledger
            fields = parse_kv(g["kv"])
            level = g.get("level") or fields.pop("level", "")
            fields.pop("level", None)
            service, event = fields.get("service", ""), fields.pop("event", "")
            trace = fields.get("trace_id", "") or (f"seq-{fields['seq']}" if "seq" in fields else "")
        return LogLine(line_no, text, name, ts, level, service, trace, event, MappingProxyType(fields))
    return LogLine(line_no, text, "", None, "", "", "", "", error="unrecognized dialect")


def _scalar(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


# --------------------------------------------------------------------------
# Line semantics
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LineState:
    """What a completed/result line says about one resource."""

    resource_id: str
    state: StateHint | None
    event_kind: str  # event family, used for the category


def _state_of(line: LogLine) -> LineState | None:
    f = line.fields
    rid = f.get("resource_id", "")
    ev = line.event
    if not rid:
        return None
    if ev == "record_lookup":  # ledger dialect: explicit record_type/result
        return LineState(rid, None, "record_lookup")
    if ev in ("profile_lookup_completed", "contact_query_completed"):
        rows = f.get("rows")
        status = f.get("http_status")
        if rows == "0" or status == "404":
            return LineState(rid, StateHint.ABSENT, ev)
        if rows is not None or status == "200":
            return LineState(rid, StateHint.PRESENT, ev)
        return LineState(rid, None, ev)
    if ev == "index_query_completed":
        result = f.get("result", "")
        hits = f.get("total_hits")
        if result == "hit" or (hits not in (None, "0")):
            return LineState(rid, StateHint.PRESENT, ev)
        if result == "miss" or hits == "0":
            return LineState(rid, StateHint.ABSENT, ev)
        return LineState(rid, None, ev)
    if ev in ("audit_record_read_completed", "retained_order_loaded"):
        rows = f.get("rows")
        return LineState(rid, StateHint.ABSENT if rows == "0" else StateHint.PRESENT, ev)
    if ev == "message_read":
        text = f.get("message_text", "")
        if text.strip().upper() == "[REDACTED]":
            return LineState(rid, StateHint.REDACTED, ev)
        return LineState(rid, StateHint.IDENTIFIABLE if pii_in_fields(f) else StateHint.PRESENT, ev)
    if ev == "restore_authorization_completed":
        decision = f.get("decision", "")
        if decision in ("deny", "allow"):
            return LineState(rid, StateHint.RESTORE_BLOCKED if decision == "deny" else StateHint.RESTORE_ALLOWED, ev)
        return LineState(rid, None, ev)
    if ev in ("connector_heartbeat", "connector_config_loaded", "connector_config_read_completed"):
        enabled = f.get("enabled")
        if enabled in ("true", "false"):
            return LineState(rid, StateHint.FLOW_ACTIVE if enabled == "true" else StateHint.FLOW_DISABLED, ev)
        return LineState(rid, None, ev)
    if ev in ("restore_candidate_evaluated", "restore_policy_read_completed", "restore_authorization_completed",
              "restore_entry_read_completed"):
        allowed = f.get("restore_allowed")
        if allowed is None and "eligible" in f:
            allowed = "true" if f.get("eligible") == "true" and f.get("deletion_block") != "true" else "false"
        if allowed in ("true", "false"):
            return LineState(rid, StateHint.RESTORE_ALLOWED if allowed == "true" else StateHint.RESTORE_BLOCKED, ev)
        return LineState(rid, None, ev)
    if ev in ("message_pii_scan", "attachment_pii_scan", "analytics_identity_scan"):
        exposed = bool(f.get("matched_value")) or f.get("direct_identifiers", "0") not in ("0", "")
        return LineState(rid, StateHint.IDENTIFIABLE if exposed else StateHint.ANONYMIZED, ev)
    if ev in ("analytics_profile_read", "analytics_profile_read_completed"):
        direct = f.get("direct_identifiers")
        pii = pii_in_fields(f)
        if direct is not None:
            return LineState(rid, StateHint.IDENTIFIABLE if direct != "0" else StateHint.ANONYMIZED, ev)
        if pii is not None:
            return LineState(rid, StateHint.IDENTIFIABLE if pii else StateHint.ANONYMIZED, ev)
        return LineState(rid, StateHint.PRESENT, ev)
    if ev == "deletion_marker_check":
        marker = f.get("marker_found")
        if marker == "false":
            return LineState(rid, StateHint.PRESENT, ev)
        if marker == "true":
            return LineState(rid, StateHint.ABSENT, ev)
        return LineState(rid, None, ev)
    if ev in ("export_download_check_completed", "export_metadata_read_completed"):
        # The export record exists; download availability is kept in state_fields.
        if f.get("http_status") == "404" or f.get("rows") == "0":
            return LineState(rid, StateHint.ABSENT, ev)
        return LineState(rid, StateHint.PRESENT, ev)
    if ev.endswith("_completed") or ev.endswith("_read_completed"):
        return LineState(rid, StateHint.PRESENT if f.get("rows", "1") != "0" else StateHint.ABSENT, ev)
    return None


_LEDGER_RESULTS = MappingProxyType({
    "FOUND": StateHint.PRESENT,
    "NOT_FOUND": StateHint.ABSENT,
    "IDENTIFIABLE": StateHint.IDENTIFIABLE,
    "ANONYMIZED": StateHint.ANONYMIZED,
    "REDACTED": StateHint.REDACTED,
    "DISABLED": StateHint.FLOW_DISABLED,
    "BLOCKED": StateHint.RESTORE_BLOCKED,
})


def ledger_state(record_type: str, result: str) -> StateHint | None:
    """Explicit ledger ``result`` vocabulary (JSON ledger, TXT ledger, log dialect g)."""
    if result == "ACTIVE":
        return StateHint.RESTORE_ALLOWED if record_type == "BACKUP_ARCHIVE" else StateHint.FLOW_ACTIVE
    return _LEDGER_RESULTS.get(result)


# --------------------------------------------------------------------------
# File-level parsing
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LogParseResult:
    observations: tuple[Observation, ...]
    line_status: tuple[tuple[int, str], ...]  # (line_no, "PARSED" | "IGNORED(<reason>)")
    lines: tuple[LogLine, ...]


def log_observations(source_id: str, text: str, manifest_time: datetime) -> LogParseResult:
    lines = tuple(parse_line(i, raw) for i, raw in enumerate(text.splitlines(), start=1))
    status: dict[int, str] = {}
    observations: list[Observation] = []

    by_trace: dict[str, list[LogLine]] = defaultdict(list)
    for line in lines:
        if not line.raw.strip():
            status[line.line_no] = "IGNORED(blank)"
        elif line.error:
            status[line.line_no] = f"IGNORED({line.error})"
        elif line.event in NOISE_EVENTS:
            status[line.line_no] = f"IGNORED(noise:{line.event})"
        elif not line.event:
            status[line.line_no] = "IGNORED(no event)"
        else:
            by_trace[line.trace or f"line-{line.line_no}"].append(line)

    for trace in sorted(by_trace):
        group = by_trace[trace]
        lookups = [ln for ln in group if any(k in ln.fields for k in LOOKUP_KEYS)]
        for line in group:
            obs = _line_observations(source_id, line, lookups, manifest_time)
            if obs:
                observations.extend(obs)
                status[line.line_no] = "PARSED"
                for ln in lookups:
                    if any(o.locator_lines and ln.line_no in o.locator_lines for o in obs):
                        status[ln.line_no] = "PARSED"
        for line in group:
            if line.line_no not in status:
                if line in lookups:
                    keys = {k: line.fields[k] for k in LOOKUP_KEYS if k in line.fields}
                    if identifiers_in_fields(keys):
                        status[line.line_no] = "IGNORED(subject lookup without resource result in trace)"
                    else:
                        status[line.line_no] = "IGNORED(lookup key is not a subject identifier)"
                elif line.fields.get("resource_id"):
                    status[line.line_no] = f"IGNORED(no state semantics for event {line.event})"
                else:
                    status[line.line_no] = f"IGNORED(no resource on event {line.event})"

    return LogParseResult(
        observations=tuple(observations),
        line_status=tuple(sorted(status.items())),
        lines=lines,
    )


def _line_observations(source_id: str, line: LogLine, lookups: list[LogLine],
                       manifest_time: datetime) -> list[Observation]:
    f = line.fields
    ls = _state_of(line)
    if ls is None:
        return []
    rid = ls.resource_id
    if ls.event_kind == "record_lookup":
        record_type = f.get("record_type", "")
        system = f.get("system", "") or canonical_system(rid, line.service)
        ident = identifiers_in_fields({"subject_reference": f.get("subject_reference", "")})
        return [Observation(
            source_id=source_id, source_kind=SourceKind.LOG, system_id=system, copy=line.service,
            collection="record_lookup", resource_id=rid, data_category=record_type,
            category_basis="record_type", identifiers_found=ident, pii_fields_present=None,
            state_hint=ledger_state(record_type, f.get("result", "")),
            state_fields=(("result", f.get("result", "")),),
            record_time=line.ts, manifest_time=manifest_time,
            locator=f"line {line.line_no}", locator_lines=(line.line_no,),
        )]

    system = canonical_system(rid, line.service)
    category, basis = category_for_event(ls.event_kind, rid)
    out: list[Observation] = []
    # State, plus any identifiers printed on the result line itself (a line can
    # carry its own lookup_key when the dialect has no separate started line).
    own_fields = dict(f)
    out.append(Observation(
        source_id=source_id, source_kind=SourceKind.LOG, system_id=system, copy=line.service,
        collection=ls.event_kind, resource_id=rid, data_category=category, category_basis=basis,
        identifiers_found=identifiers_in_fields(own_fields), pii_fields_present=pii_in_fields(own_fields),
        state_hint=ls.state, state_fields=tuple(sorted((k, v) for k, v in f.items() if k in _STATE_KEYS)),
        record_time=line.ts, manifest_time=manifest_time,
        locator=f"line {line.line_no}", locator_lines=(line.line_no,),
    ))
    # Attribution joined from the trace's lookup line(s): the link exists once both lines exist.
    for lk in lookups:
        if lk is line:
            continue
        keys = {k: lk.fields[k] for k in LOOKUP_KEYS if k in lk.fields}
        ident = identifiers_in_fields(keys)
        if not ident:
            continue
        out.append(Observation(
            source_id=source_id, source_kind=SourceKind.LOG, system_id=system, copy=line.service,
            collection=ls.event_kind, resource_id=rid, data_category=category, category_basis=basis,
            identifiers_found=ident, pii_fields_present=None, state_hint=None, state_fields=(),
            record_time=max(line.ts, lk.ts), manifest_time=manifest_time,
            locator=f"lines {lk.line_no}+{line.line_no} trace {line.trace}",
            locator_lines=(lk.line_no, line.line_no),
        ))
    return out


_STATE_KEYS = frozenset({
    "rows", "http_status", "result", "total_hits", "enabled", "scheduler_registered", "restore_allowed",
    "eligible", "deletion_block", "archive_present", "matched_value", "detector", "direct_identifiers",
    "integrity_check", "marker_found", "retention_until", "download_available", "last_delivery_status",
    "available", "decision", "access", "event_code", "message_text",
})
