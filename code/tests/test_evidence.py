"""Evidence extraction, global index and coverage (Prompt 4)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from audit.context import build_case_context
from audit.evidence import index as index_mod
from audit.evidence.index import build_index, parse_file, parse_file_cached
from audit.evidence.logs import DIALECTS, log_observations, parse_line
from audit.evidence.model import (
    CoverageKind,
    FileStatus,
    Role,
    SourceKind,
    StateHint,
    identifiers_in_fields,
    pii_in_fields,
    support_record_category,
)
from audit.identity import IdentityGraph, IdentityResolver, IdNode, IdType, email_sha256
from audit.io.loaders import ActivityEvent, EvidenceFile, UserIdentity, load_dataset, normalize_email
from audit.timeutil import parse_ts

from conftest import REAL_DATASET

T = parse_ts
needs_dataset = pytest.mark.skipif(not REAL_DATASET.is_dir(), reason="participant dataset not present")


@pytest.fixture(scope="module")
def real():
    ds = load_dataset(REAL_DATASET)
    graph = IdentityGraph.build(ds.user_identities, ds.user_audit_log)
    idx = build_index(ds.evidence_files, ds.system_activity, graph, cache_dir=None)
    return ds, graph, idx


def manifest(ds, file_id: str) -> EvidenceFile:
    return next(e for e in ds.evidence_files if e.file_id == file_id)


def obs_of(result, resource_id: str, **filters):
    out = [o for o in result.observations if o.resource_id == resource_id]
    for key, value in filters.items():
        out = [o for o in out if getattr(o, key) == value]
    return out


def ids(o) -> set[tuple[str, str]]:
    return {(h.kind.value, h.value) for h in o.identifiers_found}


# ---------------------------------------------------------------- SQL


@needs_dataset
def test_sql_narrow_evidence_54_exact(real):
    ds, _, _ = real
    r = parse_file(manifest(ds, "evidence_54"))
    assert r.status is FileStatus.PARSED and r.source_kind == "sql_narrow" and r.units == 7
    (o,) = obs_of(r, "account_005")
    assert (o.system_id, o.copy, o.collection, o.data_category) == (
        "account_service", "failover_replica", "customer_profiles", "USER_PROFILE")
    assert ids(o) == {("email", "leila.haddad@yahoo.com"), ("phone", "212648271593"), ("user_id", "user_05")}
    assert o.pii_fields_present == frozenset({"name", "email", "phone"})
    assert o.state_hint is StateHint.PRESENT and o.state_fields == (("account_status", "ACTIVE"),)
    assert o.record_time == T("2026-09-02T22:45:00Z") and o.manifest_time == T("2026-09-02T23:00:00Z")
    assert o.roles == {Role.ATTRIBUTION, Role.STATE}
    assert {(s.copy, s.kind) for s in r.coverage} == {("primary", CoverageKind.TARGETED),
                                                       ("failover_replica", CoverageKind.TARGETED)}


@needs_dataset
def test_evidence_54_omission_proves_account_001_absent_in_both_copies(real):
    _, _, idx = real
    proofs = {(s.source_id, s.copy) for s in idx.absence_proofs("account_001")}
    assert {("evidence_54", "primary"), ("evidence_54", "failover_replica")} <= proofs
    # account_005 is in the failover copy: absence is proven for the primary copy only.
    proofs_005 = {(s.source_id, s.copy) for s in idx.absence_proofs("account_005") if s.source_id == "evidence_54"}
    assert proofs_005 == {("evidence_54", "primary")}


@needs_dataset
def test_wide_inventory_omitting_account_005_does_not_prove_absence(real):
    _, _, idx = real
    scopes = [s for s in idx.coverage if s.source_id == "evidence_90"]
    assert [(s.system_id, s.kind) for s in scopes] == [("account_service", CoverageKind.WIDE)]
    assert "account_005" not in scopes[0].resource_ids
    assert not scopes[0].proves_absent("account_005")
    assert all(s.source_id != "evidence_90" for s in idx.absence_proofs("account_005"))


@needs_dataset
def test_sql_replica_copies_kept_separate(real):
    ds, _, _ = real
    r = parse_file(manifest(ds, "evidence_52"))
    assert r.source_kind == "sql_replica"
    copies = {o.copy for o in obs_of(r, "tombstone_205")}
    assert copies == {"primary", "failover_replica"}
    for o in obs_of(r, "tombstone_205"):
        assert o.data_category == "ACCOUNT_TOMBSTONE" and o.system_id == "identity_service"
        assert ids(o) == {("user_id", "user_543")} and o.pii_fields_present == frozenset()
        assert o.exposes_pii is False
    assert all(s.kind is CoverageKind.WIDE for s in r.coverage)


@needs_dataset
def test_sql_inventory_backup_restore_allowed(real):
    ds, _, _ = real
    r = parse_file(manifest(ds, "evidence_93"))
    assert r.source_kind == "sql_inventory"
    (o,) = obs_of(r, "backup_4978")
    assert (o.system_id, o.copy, o.data_category) == ("backup_service", "backup_restore_entries", "BACKUP_ARCHIVE")
    assert ids(o) == {("email", "k.appiah88@gmail.com")}
    assert o.state_hint is StateHint.RESTORE_ALLOWED
    assert o.record_time == T("2026-09-16T07:59:54Z") and o.manifest_time == T("2026-09-16T08:37:39Z")
    assert len(r.coverage) == 8 and all(s.kind is CoverageKind.WIDE for s in r.coverage)


def test_sql_dump_cannot_attach(tmp_path):
    bad = tmp_path / "evil.sql"
    bad.write_text(f"ATTACH DATABASE '{tmp_path / 'x.db'}' AS x;\n", encoding="utf-8")
    r = parse_file(EvidenceFile("evidence_x", "evidence/databases/evil.sql", "o", T("2026-01-01T00:00:00Z"), bad))
    assert r.status is FileStatus.FAILED and "not authorized" in r.reason
    assert not (tmp_path / "x.db").exists()


# ---------------------------------------------------------------- JSON shapes and TXT


@needs_dataset
def test_bundle_evidence_51_exact_and_empty_collection(real):
    ds, _, idx = real
    r = parse_file(manifest(ds, "evidence_51"))
    assert r.source_kind == "json_bundle"
    assert sorted(o.resource_id for o in r.observations) == [
        "audit_record_6909", "audit_record_7068", "tombstone_440", "tombstone_9178"]
    (t440,) = obs_of(r, "tombstone_440")
    assert ids(t440) == {("user_id", "user_541")} and t440.exposes_pii is False
    (t9178,) = obs_of(r, "tombstone_9178")
    assert t9178.pii_fields_present == frozenset({"name", "email", "phone", "email_hash"})
    assert t9178.record_time == T("2026-09-15T12:00:00Z")
    empty = [s for s in r.coverage if s.kind is CoverageKind.EMPTY_COLLECTION]
    assert [(s.system_id, s.collection) for s in empty] == [("account_service", "customer_profiles")]
    assert any(s.source_id == "evidence_51" for s in idx.absence_proofs("account_4857"))


@needs_dataset
def test_service_export_ticket_exact(real):
    ds, _, _ = real
    r = parse_file(manifest(ds, "evidence_92"))
    assert r.source_kind == "json_service_export"
    (o,) = obs_of(r, "support_5281")
    assert (o.system_id, o.copy, o.data_category) == ("support_platform", "tickets", "SUPPORT_MESSAGE")
    assert o.category_basis == "collection:tickets; content:shared context in message text ('order')"
    assert ids(o) == {("email", "noah.f438085@outlook.com")} and o.pii_fields_present == frozenset({"email"})
    assert o.record_time == T("2026-09-15T10:48:45Z") and o.manifest_time == T("2026-09-15T11:44:55Z")
    assert all(s.kind is CoverageKind.LISTED_ONLY for s in r.coverage)


@needs_dataset
@pytest.mark.parametrize("file_id,resource_id,trap_time", [
    ("evidence_13", "account_1417", "2026-08-14T09:00:00Z"),
    ("evidence_36", "account_5043", "2026-04-11T12:00:00Z"),
])
def test_ledger_trap_rows_keep_their_own_record_time(real, file_id, resource_id, trap_time):
    ds, _, _ = real
    r = parse_file(manifest(ds, file_id))
    assert r.source_kind == "json_ledger"
    rows = sorted(obs_of(r, resource_id), key=lambda o: o.record_time)
    assert [o.state_hint for o in rows] == [StateHint.ABSENT, StateHint.PRESENT]
    assert rows[0].record_time == rows[0].manifest_time
    assert rows[1].record_time == T(trap_time) > rows[1].manifest_time
    assert all(o.data_category == "USER_PROFILE" and o.category_basis == "record_type" for o in rows)


@needs_dataset
def test_single_collection_analytics(real):
    ds, _, _ = real
    r = parse_file(manifest(ds, "evidence_56"))
    assert r.source_kind == "json_collection"
    (anon,) = obs_of(r, "analytics_901")
    assert anon.identifiers_found == () and anon.pii_fields_present == frozenset() and anon.exposes_pii is False
    (ident,) = obs_of(r, "analytics_824")
    assert ("user_id", "user_824") in ids(ident)
    assert ident.pii_fields_present == frozenset({"email", "phone", "email_hash"})


@needs_dataset
def test_txt_ledger_rows(real):
    ds, _, _ = real
    r = parse_file(manifest(ds, "evidence_03"))
    assert r.source_kind == "txt_ledger" and r.units == 41
    (o,) = obs_of(r, "support_864")
    assert (o.data_category, o.state_hint) == ("SUPPORT_MESSAGE", StateHint.IDENTIFIABLE)
    assert ids(o) == {("email", "novak.tomasz@icloud.com")} and o.record_time == T("2026-10-01T12:00:00Z")
    (anon,) = obs_of(r, "analytics_9447")
    assert anon.identifiers_found == () and anon.state_hint is StateHint.ANONYMIZED
    assert {s for _, s in r.line_status} <= {"PARSED", "IGNORED(blank)", "IGNORED(heading or prose)"}
    text = manifest(ds, "evidence_03").abs_path.read_text(encoding="utf-8")
    assert len(r.line_status) == len(text.splitlines())


# ---------------------------------------------------------------- logs

REAL_LINES = {
    "kv": ("resource_lookup_trace_20260310_061801.log",
           r"2026-03-10T06:18:01Z level=INFO service=account_service trace_id=rb-061801-001 "
           r"event=profile_lookup_completed resource_id=account_6523 rows=0 http_status=404"),
    "bracket": ("application_trace_eu_north_20260302.log",
                r'2026-02-22T10:58:51Z [DEBUG] [account_service] [tr-9071194] profile_lookup_completed: '
                r'instance="account-1" pod="account-0410" region="ap-south-1" resource_id="account_7023" rows="1" '
                r'http_status="200" duration_ms="59"'),
    "pipe": ("operations_stream_me_central_20260203.log",
             r'2026-02-03T05:51:30Z | DEBUG | security_service | tr-4612767 | audit_record_read_completed | '
             r'instance="security-1" pod="security-5049" region="eu-west-1" resource_id="audit_record_4027" '
             r'integrity_check="passed" rows="1"'),
    "json": ("structured_service_events_eu_west_20260918.log",
             r'2026-09-10T08:56:17Z {"severity":"DEBUG","logger":"account_service","service":"account_service",'
             r'"instance":"account-6","pod":"account-ca1e","region":"us-east-2","trace_id":"tr-5563868",'
             r'"event":"profile_lookup_started","lookup_key":"collins.grace@icloud.com","attempt":"1"}'),
    "syslog": ("syslog_archive_us_east_20260824.log",
               r'2026-08-22T10:51:17Z <15>1 node-1 account_service tr-4973247 - - level=DEBUG instance="account-2" '
               r'pod="account-0525" region="eu-west-1" resource_id="account_1785" event="profile_lookup_completed" '
               r'rows="1" http_status="200" duration_ms="50"'),
    "cloud": ("cloud_runtime_export_af_south_20260930.log",
              r'2026-09-30T11:51:03Z requestId=tr-2263120 level=DEBUG function=profile_service '
              r'message="instance=\"profile-3\" pod=\"profile-c062\" region=\"us-east-2\" '
              r'resource_id=\"account_66777\" event=\"profile_lookup_completed\" rows=\"1\" http_status=\"200\" '
              r'duration_ms=\"53\" correlation_key=\"a.watanabe06@yahoo.com\""'),
    "ledger": ("notification_delivery_20260315.log",
               r'2026-03-15T07:00:00Z INFO service=downstream_delivery_service event=record_lookup seq=1 '
               r'system="account_service" resource_id="account_022" record_type="USER_PROFILE" result="NOT_FOUND" '
               r'subject_reference="zofia-novak@gmail.com"'),
}

EXPECTED = {
    "kv": ("account_service", "rb-061801-001", "profile_lookup_completed", "account_6523", StateHint.ABSENT),
    "bracket": ("account_service", "tr-9071194", "profile_lookup_completed", "account_7023", StateHint.PRESENT),
    "pipe": ("security_service", "tr-4612767", "audit_record_read_completed", "audit_record_4027", StateHint.PRESENT),
    "json": ("account_service", "tr-5563868", "profile_lookup_started", None, None),
    "syslog": ("account_service", "tr-4973247", "profile_lookup_completed", "account_1785", StateHint.PRESENT),
    "cloud": ("profile_service", "tr-2263120", "profile_lookup_completed", "account_66777", StateHint.PRESENT),
    "ledger": ("downstream_delivery_service", "seq-1", "record_lookup", "account_022", StateHint.ABSENT),
}


def test_every_dialect_has_a_real_line_test():
    assert set(REAL_LINES) == {name for name, _ in DIALECTS}


@needs_dataset
@pytest.mark.parametrize("dialect", sorted(REAL_LINES))
def test_log_dialect_on_real_line(dialect):
    filename, raw = REAL_LINES[dialect]
    assert raw in (REAL_DATASET / "evidence" / "logs" / filename).read_text(encoding="utf-8").splitlines()
    line = parse_line(1, raw)
    service, trace, event, rid, state = EXPECTED[dialect]
    assert (line.dialect, line.error) == (dialect, "")
    assert (line.service, line.trace, line.event) == (service, trace, event)
    assert line.ts == T(raw[:20])
    result = log_observations("evidence_t", raw, T("2026-12-31T00:00:00Z"))
    if rid is None:
        assert line.fields["lookup_key"] == "collins.grace@icloud.com"
        assert result.observations == ()
        assert result.line_status == ((1, "IGNORED(subject lookup without resource result in trace)"),)
    else:
        state_obs = [o for o in result.observations if o.state_hint is not None]
        assert [(o.resource_id, o.state_hint) for o in state_obs] == [(rid, state)]
        assert result.line_status == ((1, "PARSED"),)


def test_cloud_dialect_unescapes_and_maps_system():
    _, raw = REAL_LINES["cloud"]
    line = parse_line(1, raw)
    assert line.fields["correlation_key"] == "a.watanabe06@yahoo.com"
    (o,) = log_observations("e", raw, T("2026-12-31T00:00:00Z")).observations
    assert o.system_id == "account_service" and o.copy == "profile_service"
    assert ids(o) == {("email", "a.watanabe06@yahoo.com")}


def test_log_trace_join_keeps_attribution_and_state_apart():
    text = "\n".join([
        '2026-09-16T08:57:31Z {"severity":"DEBUG","service":"account_service","trace_id":"tr-1",'
        '"event":"profile_lookup_started","lookup_key":"K.Appiah88@gmail.com","attempt":"1"}',
        '2026-09-16T08:57:32Z {"severity":"DEBUG","service":"account_service","trace_id":"tr-1",'
        '"event":"connection_acquired","pool":"p"}',
        '2026-09-16T08:57:34Z {"severity":"INFO","service":"account_service","trace_id":"tr-1",'
        '"resource_id":"account_3960","event":"profile_lookup_completed","rows":"0","http_status":"404"}',
        "",
        "garbage line",
    ])
    r = log_observations("e", text, T("2026-09-18T11:55:24Z"))
    state = [o for o in r.observations if o.state_hint is not None]
    attr = [o for o in r.observations if o.state_hint is None]
    assert [(o.resource_id, o.state_hint, o.identifiers_found) for o in state] == [
        ("account_3960", StateHint.ABSENT, ())]
    assert [(o.resource_id, ids(o), o.locator_lines, o.record_time) for o in attr] == [
        ("account_3960", {("email", "k.appiah88@gmail.com")}, (1, 3), T("2026-09-16T08:57:34Z"))]
    assert dict(r.line_status) == {1: "PARSED", 2: "IGNORED(noise:connection_acquired)", 3: "PARSED",
                                   4: "IGNORED(blank)", 5: "IGNORED(unrecognized dialect)"}


@needs_dataset
def test_case_09_log_links_are_record_time_usable_but_not_citable(real):
    ds, _, idx = real
    r = parse_file(manifest(ds, "evidence_06"))
    attr = [o for o in obs_of(r, "account_3960") if Role.ATTRIBUTION in o.roles]
    assert attr and all(o.record_time <= T("2026-09-16T09:00:00Z") < o.manifest_time for o in attr)
    states = {o.state_hint for o in obs_of(r, "audit_record_4902")}
    assert StateHint.PRESENT in states


@needs_dataset
def test_every_log_line_is_parsed_or_ignored(real):
    ds, _, idx = real
    for f in idx.files:
        if f.parser != "log":
            continue
        text = manifest(ds, f.file_id).abs_path.read_text(encoding="utf-8")
        assert len(f.line_status) == len(text.splitlines()) == f.units
        for _, status in f.line_status:
            assert status == "PARSED" or (status.startswith("IGNORED(") and status.endswith(")"))
        assert not any("unrecognized" in s or "bad " in s for _, s in f.line_status)


# ---------------------------------------------------------------- PDF, aliases, lineage


@needs_dataset
def test_pdf_attachment_exact(real):
    ds, _, _ = real
    r = parse_file(manifest(ds, "evidence_58"))
    (o,) = r.observations
    assert (o.resource_id, o.system_id, o.data_category) == ("support_001", "support_platform", "SUPPORT_ATTACHMENT")
    assert ids(o) == {("email", "priya.raman@gmail.com"), ("phone", "919876573142")}
    assert o.pii_fields_present == frozenset({"email", "phone"}) and o.state_hint is StateHint.PRESENT
    assert o.record_time == T("2026-09-12T07:30:00Z")


@needs_dataset
def test_pdf_mentions_resolved_by_alias_or_reported(real):
    _, _, idx = real
    (via_alias,) = [o for o in idx.by_resource["export_1842"] if o.source_id == "evidence_18"]
    assert "activity_4009" in via_alias.category_basis and via_alias.data_category == "USER_EXPORT"
    assert ("user_id", "user_18") in ids(via_alias)
    assert via_alias.record_time == T("2026-07-18T11:07:01Z")  # the alias link exists only from then on
    (left,) = idx.unresourced
    assert left.source_id == "evidence_27" and "ORD-20264118" in left.references


def test_pdf_corrupt_and_encrypted_fail(tmp_path):
    for name, data, reason in (("a.pdf", b"not a pdf", "not a PDF"),
                               ("b.pdf", b"%PDF-1.4\n/Encrypt 5 0 R\n", "encrypted")):
        p = tmp_path / name
        p.write_bytes(data)
        r = parse_file(EvidenceFile("evidence_p", f"evidence/documents/{name}", "o", T("2026-01-01T00:00:00Z"), p))
        assert r.status is FileStatus.FAILED and reason in r.reason


@needs_dataset
def test_lineage_edges_with_provenance(real):
    _, _, idx = real
    edges = {(e.upstream, e.downstream, e.kind, e.source_id) for e in idx.lineage}
    assert ("account_006", "search_001", "source_resource_id", "evidence_57") in edges
    assert ("data_flow_8165", "search_2818", "connector_repopulated", "activity_82") in edges
    assert ("backup_9287", "search_4882", "restore_repopulated", "activity_3387") in edges
    assert sum(1 for e in idx.lineage if e.kind == "connector_repopulated") == 31
    assert any(e.downstream == "search_001" for e in idx.lineage_by_resource["account_006"])


# ---------------------------------------------------------------- exposure and categories


def test_exposure_is_null_ness_regardless_of_subject_and_phone_format():
    a = pii_in_fields({"name": None, "email": None, "phone": "+44 (7700) 900-111", "email_hash": None})
    b = pii_in_fields({"name": None, "email": None, "phone": "447700900111", "email_hash": None})
    assert a == b == frozenset({"phone"})
    assert pii_in_fields({"name": None, "email": "null", "phone": "", "email_hash": None}) == frozenset()
    assert pii_in_fields({"resource_id": "x", "subject_reference": "user_1"}) is None
    assert pii_in_fields({"message_text": "send it to someone.else@example.com"}) == frozenset({"email"})
    h1, h2 = identifiers_in_fields({"phone": "+44 (7700) 900-111"}), identifiers_in_fields({"phone": "447700900111"})
    assert [h.value for h in h1] == [h.value for h in h2] == ["447700900111"]


def test_tombstone_with_non_null_phone_is_exposed(tmp_path):
    bundle = {"exported_at": "2026-09-15T12:00:00Z", "source": "s", "snapshots": [{
        "captured_at": "2026-09-15T12:00:00Z", "data_store": "identity_service",
        "collection": "deleted_customer_references", "records": [
            {"resource_id": "tombstone_1", "subject_reference": "user_1", "name": None, "email": None,
             "phone": "+1 (555) 010-0000", "email_hash": None, "account_status": "DELETED"},
            {"resource_id": "tombstone_2", "subject_reference": "user_2", "name": None, "email": None,
             "phone": None, "email_hash": None, "account_status": "DELETED"}]}]}
    p = tmp_path / "b.json"
    p.write_text(json.dumps(bundle), encoding="utf-8")
    r = parse_file(EvidenceFile("evidence_b", "evidence/records/b.json", "o", T("2026-09-15T12:00:00Z"), p))
    exposed = {o.resource_id: o.exposes_pii for o in r.observations}
    assert exposed == {"tombstone_1": True, "tombstone_2": False}
    assert all(o.data_category == "ACCOUNT_TOMBSTONE" for o in r.observations)


def test_support_record_rule():
    no_signal = support_record_category({"message_excerpt": "Customer asked support to correct delivery details."})
    assert no_signal[0] == "SUPPORT_MESSAGE" and "[weak]" in no_signal[1]
    for text in ("Customer followed up about an order update.", "Agent replied in the thread.",
                 "See ORD-20264118 for details."):
        category, basis = support_record_category({"message_excerpt": text})
        assert category == "SUPPORT_MESSAGE" and "[weak]" not in basis and "shared context" in basis
    attachment = support_record_category({"file_name": "x.pdf", "uploaded_by": "a@b.co"})
    assert attachment[0] == "SUPPORT_ATTACHMENT" and "[weak]" in attachment[1]
    assert support_record_category({"requester_email": "a@b.co"})[0] == "UNDETERMINED"
    assert support_record_category({"message_excerpt": "m", "file_name": "x.pdf"})[0] == "UNDETERMINED"


@needs_dataset
def test_category_resolution_explicit_beats_weak(real):
    _, _, idx = real
    assert idx.category("support_2283").category == "SUPPORT_ATTACHMENT"
    assert "overrides weak" in idx.category("support_2283").basis
    assert idx.category("support_864").category == "SUPPORT_MESSAGE"
    undecided = sorted(r for r, c in idx.categories.items() if c.category == "UNDETERMINED")
    assert undecided == ["support_002", "support_4104", "support_5914"]
    assert not [r for r, c in idx.categories.items() if c.category == "CONFLICTED"]


@needs_dataset
def test_shared_context_semantic_on_real_support_records(real):
    _, _, idx = real
    support = {r: c for r, c in idx.categories.items() if r.startswith("support_")}
    weak = sorted(r for r, c in support.items() if c.basis == "weak evidence only")
    shared = sorted(r for r, c in support.items()
                    if c.basis == "explicit" and any("shared context" in b for _, b in c.candidates)
                    and all("shared context" in b or "[weak]" in b for _, b in c.candidates))
    assert len(weak) == 33
    assert shared == ["support_1364", "support_2897", "support_3980", "support_5049", "support_5400"]
    assert all(support[r].category == "SUPPORT_MESSAGE" for r in shared)
    # No explicit attachment carries a shared-context signal, so no decision flips.
    for r, c in support.items():
        if any("shared context" in b for _, b in c.candidates):
            assert c.category == "SUPPORT_MESSAGE"
    # The attachment catalog's "belongs only to" wording is rule_06's condition.
    obj = idx.category("object_19")
    assert obj.category == "SUPPORT_ATTACHMENT" and obj.basis == "explicit"


# ---------------------------------------------------------------- conflicts


def _ident(uid: str, email: str) -> UserIdentity:
    return UserIdentity(uid, uid, email, normalize_email(email), "", email_sha256(email), T("2026-01-01T00:00:00Z"))


def _link(aid: str, rid: str, email: str, uid: str, when: str) -> ActivityEvent:
    return ActivityEvent(aid, T(when), "LINK_RESOURCE_IDENTITY", "data_catalog", "marketing_platform", rid, "SUCCESS",
                         f"Data catalog linked {rid} ({rid}) to {email} and {uid}.")


def test_conflicting_attribution_records_both_links_and_marks_conflicted():
    graph = IdentityGraph.build([_ident("user_09", "kwame-mensah@proton.me"), _ident("user_99", "sj.park@naver.com")], [])
    events = [_link("activity_1", "marketing_001", "kwame-mensah@proton.me", "user_09", "2026-09-16T07:27:01Z"),
              _link("activity_2", "marketing_001", "sj.park@naver.com", "user_99", "2026-09-16T07:30:00Z")]
    idx = build_index([], events, graph)
    conflict = idx.conflicts["marketing_001"]
    assert conflict.users == ("user_09", "user_99")
    assert sorted(link.observation.source_id for link in conflict.links) == ["activity_1", "activity_2"]
    assert len(idx.by_resource["marketing_001"]) == 2
    from audit.identity import resolve_email
    kept, conflicted = idx.kept_resources(resolve_email(graph, "kwame-mensah@proton.me", T("2026-10-01T00:00:00Z")))
    assert kept == () and conflicted == ("marketing_001",)


@needs_dataset
def test_real_text_layer_has_no_attribution_conflicts(real):
    # marketing_001's second subject is only in the marketing screenshot (Prompt 5).
    _, _, idx = real
    assert dict(idx.conflicts) == {}
    assert [o.source_id for o in idx.by_resource["marketing_001"]] == ["activity_4008"]


# ---------------------------------------------------------------- isolation, cache, ledger


def _mini_files(tmp_path: Path) -> list[EvidenceFile]:
    good_line = REAL_LINES["ledger"][1]
    files = {"good.log": good_line + "\n", "bad.json": "{not json", "bad.sql": "CREATE TABL broken;",
             "shot.png": "png bytes"}
    out = []
    for i, (name, text) in enumerate(sorted(files.items()), start=1):
        p = tmp_path / name
        p.write_text(text, encoding="utf-8")
        out.append(EvidenceFile(f"evidence_{i:02d}", f"evidence/{name}", "o", T("2026-03-15T07:00:00Z"), p))
    out.append(EvidenceFile("evidence_99", "evidence/missing.log", "o", T("2026-03-15T07:00:00Z"),
                            tmp_path / "missing.log"))
    return out


def test_corrupt_file_fails_without_affecting_others(tmp_path):
    files = _mini_files(tmp_path)
    idx = build_index(files, [], None)
    status = {f.file_path: (f.status, f.reason) for f in idx.files}
    assert status["evidence/bad.json"][0] is FileStatus.FAILED and "invalid JSON" in status["evidence/bad.json"][1]
    assert status["evidence/bad.sql"][0] is FileStatus.FAILED
    assert status["evidence/missing.log"][0] is FileStatus.FAILED
    assert status["evidence/shot.png"][0] is FileStatus.DEFERRED_TO_VLM
    assert status["evidence/good.log"][0] is FileStatus.PARSED
    good = next(f for f in files if f.file_path == "evidence/good.log")
    alone = build_index([good], [], None)
    assert alone.observations == tuple(o for o in idx.observations if o.source_id == good.file_id)
    assert len(idx.files) == len(files)


def test_parse_cache_hit_and_corrupt_cache_entry(tmp_path, monkeypatch):
    files = _mini_files(tmp_path)
    cache = tmp_path / "cache"
    first = build_index(files, [], None, cache_dir=cache)
    assert len(list(cache.glob("*.pickle"))) == 1  # only the PARSED log; failures are not cached

    def boom(_ef):
        raise AssertionError("parse_file must not run on a cache hit")

    good = next(f for f in files if f.file_path == "evidence/good.log")
    monkeypatch.setattr(index_mod, "parse_file", boom)
    assert parse_file_cached(good, cache) == first.file(good.file_id)
    monkeypatch.undo()
    (entry,) = cache.glob("*.pickle")
    entry.write_bytes(b"corrupt")
    assert parse_file_cached(good, cache) == first.file(good.file_id)


@needs_dataset
def test_ledger_reconciles_with_manifest(real):
    ds, _, idx = real
    assert len(idx.files) == len(ds.evidence_files) == 94
    assert [f.file_id for f in idx.files] == sorted(e.file_id for e in ds.evidence_files)
    by_status = {s: sum(1 for f in idx.files if f.status is s) for s in FileStatus}
    assert by_status == {FileStatus.PARSED: 83, FileStatus.DEFERRED_TO_VLM: 11, FileStatus.FAILED: 0}
    assert all(f.file_path.endswith(".png") for f in idx.files if f.status is FileStatus.DEFERRED_TO_VLM)
    file_obs = sum(len(f.observations) for f in idx.files)
    activity_obs = sum(1 for o in idx.observations if o.source_kind is SourceKind.ACTIVITY)
    alias_obs = sum(1 for o in idx.observations if "via alias" in o.locator)
    assert file_obs + activity_obs + alias_obs == len(idx.observations)
    assert activity_obs == 12 and alias_obs == 1


@needs_dataset
def test_index_is_read_only(real):
    _, _, idx = real
    with pytest.raises(TypeError):
        idx.by_resource["x"] = ()  # type: ignore[index]
    with pytest.raises(AttributeError):
        idx.observations = ()  # type: ignore[misc]


# ---------------------------------------------------------------- spike cases

SPIKE_KEPT = {
    "case_01": set(),
    "case_05": {"account_005"},
    "case_09": {"backup_4978", "account_3960", "audit_record_4902"},
    "case_11": {"account_4248", "search_052", "analytics_2034", "support_864", "data_flow_9522", "audit_record_9394"},
    "case_31": {"audit_record_6909", "tombstone_440"},
    "case_32": {"tombstone_9178", "audit_record_7068"},
}


@needs_dataset
@pytest.mark.parametrize("case_id", sorted(SPIKE_KEPT))
def test_spike_case_kept_resources_reproduced(real, case_id):
    ds, graph, idx = real
    request = next(r for r in ds.sample_deletion_requests if r.case_id == case_id)
    identity = IdentityResolver(graph).resolve(build_case_context(request))
    kept, conflicted = idx.kept_resources(identity)
    assert set(kept) == SPIKE_KEPT[case_id] and conflicted == ()


@needs_dataset
def test_case_09_decoys_of_user_62_not_attributed(real):
    ds, graph, idx = real
    request = next(r for r in ds.sample_deletion_requests if r.case_id == "case_09")
    attributed = idx.attributing_observations(IdentityResolver(graph).resolve(build_case_context(request)))
    assert not {"backup_3933", "data_flow_6846", "support_6334"} & set(attributed)
    assert IdNode(IdType.USER_ID, "user_62") in idx.by_identifier
