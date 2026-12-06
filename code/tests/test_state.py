"""State reconstruction (Prompt 6 checkpoint): transitions, gates, conflicts, copies, duplicates."""

from __future__ import annotations

import itertools

import pytest

from audit.evidence.model import CoverageKind, CoverageScope, IdentifierHit, Observation, SourceKind, StateHint
from audit.identity import IdType
from audit.io.loaders import ActivityEvent
from audit.state import (
    FIRST_OBSERVATION,
    PRIMARY,
    RECORD_TRANSITIONS,
    FlowState,
    RecordState,
    RestoreState,
    StateIndex,
    claims_from_activity,
    copy_role,
    transition_table_markdown,
)
from audit.timeutil import parse_ts

from conftest import REAL_DATASET

T = parse_ts
AUDIT = T("2026-09-30T12:00:00Z")
EMAIL = IdentifierHit(IdType.EMAIL, "a@example.com", "email")
UID = IdentifierHit(IdType.USER_ID, "user_1", "customer_reference")


def obs(rid, hint, at, source="evidence_1", kind=SourceKind.LOG, copy="search_service", pii=None, ids=(),
        manifest=None, locator="line 1"):
    return Observation(
        source_id=source, source_kind=kind, system_id="search_service", copy=copy, collection="c",
        resource_id=rid, data_category="SEARCH_INDEX_ENTRY", category_basis="test", identifiers_found=tuple(ids),
        pii_fields_present=None if pii is None else frozenset(pii), state_hint=hint, state_fields=(),
        record_time=T(at), manifest_time=T(manifest or at), locator=locator)


def act(aid, at, etype, rid, details="", result="SUCCESS"):
    return ActivityEvent(aid, T(at), etype, "x", "y", rid, result, details)


def build(observations, activity=(), coverage=(), kinds=None):
    return StateIndex.build(observations, coverage, activity, kinds or {})


def test_transition_tables_are_data_and_cover_every_record_pair():
    states = [RecordState.PRESENT, RecordState.ABSENT, RecordState.REDACTED, RecordState.ANONYMIZED]
    assert {(a, b) for a in states for b in states if a != b} == set(RECORD_TRANSITIONS)
    md = transition_table_markdown()
    assert "| flow | DISABLED | ACTIVE | reenabled |" in md
    assert "| restore | BLOCKED | RESTORABLE | reopened |" in md


def test_delete_then_sync_resurrection():
    sidx = build(
        [obs("search_1", StateHint.PRESENT, "2026-09-01T00:00:00Z", pii={"email"}, ids=[EMAIL], source="evidence_1"),
         obs("search_1", StateHint.ABSENT, "2026-09-05T00:00:00Z", source="evidence_2"),
         obs("search_1", StateHint.PRESENT, "2026-09-20T00:00:00Z", pii={"email"}, ids=[EMAIL], source="evidence_3")],
        [act("activity_1", "2026-09-04T00:00:00Z", "DELETE_RECORD", "search_1"),
         act("activity_2", "2026-09-10T00:00:00Z", "SYNC_RECORD", "data_flow_9",
             "Active connector repopulated downstream resource search_1.")])
    rs = sidx.resource_state("search_1", AUDIT)
    assert rs.record.state is RecordState.PRESENT
    (copy,) = rs.record.copies
    assert [m.transition for m in copy.timeline] == [FIRST_OBSERVATION, "deleted", "resurrected"]
    assert copy.timeline[1].explained_by == ("activity_1",)
    assert copy.timeline[2].explained_by == ("activity_2",)
    assert copy.proof(AUDIT).source_id == "evidence_3"
    assert not rs.record.diagnostics
    # The connector claim also says the flow was running; it is a claim, not a flow state.
    assert sidx.resource_state("data_flow_9", AUDIT).flow.state is FlowState.UNKNOWN


def test_claims_alone_never_set_state():
    sidx = build([], [act("activity_1", "2026-09-04T00:00:00Z", "DELETE_RECORD", "account_1")])
    rs = sidx.resource_state("account_1", AUDIT)
    assert rs.record.state is RecordState.UNKNOWN
    assert [c.activity_id for c in rs.record.pending_claims] == ["activity_1"]
    assert "unconfirmed_claim:activity_1:delete->ABSENT" in rs.record.diagnostics


def test_failed_claims_propose_nothing():
    (claim,) = claims_from_activity([act("activity_1", "2026-09-04T00:00:00Z", "DELETE_RECORD", "a_1",
                                         result="FAILED")])
    assert claim.proposed is None


def test_redact_then_import_reidentifies():
    sidx = build(
        [obs("support_1", StateHint.REDACTED, "2026-09-01T00:00:00Z", source="evidence_1", kind=SourceKind.TXT_LEDGER),
         obs("support_1", StateHint.PRESENT, "2026-09-10T00:00:00Z", pii={"email"}, ids=[EMAIL], source="evidence_2",
             kind=SourceKind.JSON_BUNDLE)])
    rs = sidx.resource_state("support_1", AUDIT)
    assert rs.record.state is RecordState.PRESENT
    assert rs.record.deciding_copy.exposure == frozenset({"email"})
    assert [m.transition for m in rs.record.deciding_copy.timeline] == [FIRST_OBSERVATION, "reidentified"]
    assert any(d.startswith("unexplained_reidentified") for d in rs.record.diagnostics)


def test_existence_only_observation_keeps_redacted_state():
    sidx = build(
        [obs("tombstone_1", StateHint.PRESENT, "2026-09-01T00:00:00Z", pii=set(), ids=[UID], source="evidence_1"),
         obs("tombstone_1", StateHint.PRESENT, "2026-09-10T00:00:00Z", source="evidence_2")])  # rows=1, no fields
    rs = sidx.resource_state("tombstone_1", AUDIT)
    assert rs.record.state is RecordState.REDACTED
    copy = rs.record.deciding_copy
    assert [m.transition for m in copy.timeline] == [FIRST_OBSERVATION, "unchanged"]
    assert copy.proof(AUDIT, informative=True).source_id == "evidence_1"
    assert copy.proof(AUDIT).source_id == "evidence_2"


def test_flow_reenabled():
    sidx = build([obs("data_flow_1", StateHint.FLOW_DISABLED, "2026-09-01T00:00:00Z", source="evidence_1"),
                  obs("data_flow_1", StateHint.FLOW_ACTIVE, "2026-09-10T00:00:00Z", source="evidence_2")],
                 [act("activity_1", "2026-09-05T00:00:00Z", "CHECK_DATA_FLOW", "data_flow_1")])
    rs = sidx.resource_state("data_flow_1", AUDIT)
    assert rs.flow.state is FlowState.ACTIVE
    assert rs.flow.deciding_copy.timeline[-1].transition == "reenabled"
    assert rs.flow.deciding_copy.timeline[-1].explained_by == ("activity_1",)


def test_restore_reopened():
    sidx = build([obs("backup_1", StateHint.RESTORE_BLOCKED, "2026-09-01T00:00:00Z", source="evidence_1"),
                  obs("backup_1", StateHint.RESTORE_ALLOWED, "2026-09-10T00:00:00Z", source="evidence_2")])
    rs = sidx.resource_state("backup_1", AUDIT)
    assert rs.restore.state is RestoreState.RESTORABLE
    assert rs.restore.deciding_copy.timeline[-1].transition == "reopened"
    assert "unexplained_reopened" in rs.restore.diagnostics[0]


def test_same_timestamp_contradiction_is_order_independent():
    at = "2026-09-10T00:00:00Z"
    items = [obs("search_1", StateHint.ABSENT, at, source="evidence_2", kind=SourceKind.LOG),
             obs("search_1", StateHint.PRESENT, at, source="evidence_9", kind=SourceKind.SQL_REPLICA, pii={"email"}),
             obs("search_1", StateHint.ABSENT, at, source="evidence_5", kind=SourceKind.JSON_LEDGER)]
    results = set()
    for perm in itertools.permutations(items):
        rs = build(list(perm)).resource_state("search_1", AUDIT)
        results.add((rs.record.state, rs.record.deciding_copy.timeline[-1].winner.source_id, rs.record.diagnostics))
    assert len(results) == 1
    state, winner, diags = results.pop()
    assert (state, winner) == (RecordState.PRESENT, "evidence_9")  # SQL dump outranks log and ledger
    assert diags == ("same_time_contradiction_resolved:primary:evidence_9 over evidence_2,evidence_5",)


def test_same_rank_tie_goes_to_smaller_source_id_in_any_order():
    at = "2026-09-10T00:00:00Z"
    a = obs("search_1", StateHint.ABSENT, at, source="evidence_2")
    b = obs("search_1", StateHint.PRESENT, at, source="evidence_10", pii={"email"})
    for order in ([a, b], [b, a]):
        rs = build(order).resource_state("search_1", AUDIT)
        assert rs.record.deciding_copy.timeline[-1].winner.source_id == "evidence_10"  # "evidence_10" < "evidence_2"


def test_same_source_contradiction_is_conflicted():
    at = "2026-09-10T00:00:00Z"
    items = [obs("search_1", StateHint.ABSENT, at, locator="line 1"),
             obs("search_1", StateHint.PRESENT, at, pii={"email"}, locator="line 2")]
    for order in (items, items[::-1]):
        rs = build(order).resource_state("search_1", AUDIT)
        assert rs.record.state is RecordState.CONFLICTED
        assert rs.record.conflicted_copies == (PRIMARY,)
        assert any(d.startswith("same_source_contradiction") for d in rs.record.diagnostics)


def test_later_observation_resolves_an_earlier_conflict():
    items = [obs("search_1", StateHint.ABSENT, "2026-09-10T00:00:00Z", locator="line 1"),
             obs("search_1", StateHint.PRESENT, "2026-09-10T00:00:00Z", pii={"email"}, locator="line 2"),
             obs("search_1", StateHint.ABSENT, "2026-09-12T00:00:00Z", source="evidence_3")]
    rs = build(items).resource_state("search_1", AUDIT)
    assert rs.record.state is RecordState.ABSENT


def test_exactly_at_audit_at_is_visible_one_second_later_is_not():
    items = [obs("search_1", StateHint.PRESENT, "2026-09-01T00:00:00Z", pii={"email"}, source="evidence_1"),
             obs("search_1", StateHint.ABSENT, "2026-09-30T12:00:00Z", source="evidence_2")]
    assert build(items).resource_state("search_1", AUDIT).record.state is RecordState.ABSENT
    items[1] = obs("search_1", StateHint.ABSENT, "2026-09-30T12:00:01Z", source="evidence_2")
    assert build(items).resource_state("search_1", AUDIT).record.state is RecordState.PRESENT
    late_claim = act("activity_1", "2026-09-30T12:00:01Z", "DELETE_RECORD", "search_1")
    rs = build(items[:1], [late_claim]).resource_state("search_1", AUDIT)
    assert rs.record.pending_claims == ()


def test_record_usable_but_file_not_citable():
    items = [obs("account_1", StateHint.ABSENT, "2026-09-30T11:00:00Z", manifest="2026-10-02T00:00:00Z")]
    rs = build(items).resource_state("account_1", AUDIT)
    assert rs.record.state is RecordState.ABSENT
    assert rs.record.deciding_copy.proof(AUDIT) is None


def test_old_proof_does_not_survive_a_later_change():
    items = [obs("account_1", StateHint.ABSENT, "2026-09-01T00:00:00Z", source="evidence_1"),
             obs("account_1", StateHint.PRESENT, "2026-09-02T00:00:00Z", source="evidence_2", pii={"email"},
                 manifest="2026-10-02T00:00:00Z"),
             obs("account_1", StateHint.ABSENT, "2026-09-03T00:00:00Z", source="evidence_3",
                 manifest="2026-10-02T00:00:00Z")]
    rs = build(items).resource_state("account_1", AUDIT)
    assert rs.record.state is RecordState.ABSENT
    assert rs.record.deciding_copy.proof(AUDIT) is None  # evidence_1 predates the PRESENT moment


def test_duplicates_are_counted_once():
    one = obs("search_1", StateHint.PRESENT, "2026-09-01T00:00:00Z", pii={"email"})
    rs = build([one, one, one]).resource_state("search_1", AUDIT)
    copy = rs.record.deciding_copy
    assert (copy.observations, copy.duplicates, len(copy.timeline)) == (1, 2, 1)


def test_replicas_are_separate_copies_and_omission_needs_targeted_scope():
    replica = obs("account_1", StateHint.PRESENT, "2026-09-01T00:00:00Z", copy="failover_replica", pii={"email"},
                  source="evidence_1", kind=SourceKind.SQL_NARROW)
    targeted = CoverageScope("evidence_1", "account_service", "primary", "customer_profiles", CoverageKind.TARGETED,
                             T("2026-09-01T00:00:00Z"), T("2026-09-01T00:00:00Z"), frozenset())
    wide = CoverageScope("evidence_7", "account_service", "read_replica", "customer_data",
                         CoverageKind.WIDE, T("2026-09-20T00:00:00Z"), T("2026-09-20T00:00:00Z"), frozenset())
    sidx = build([replica], coverage=[targeted, wide],
                 kinds={"evidence_1": SourceKind.SQL_NARROW, "evidence_7": SourceKind.SQL_REPLICA})
    rs = sidx.resource_state("account_1", AUDIT)
    assert {c.copy: c.state for c in rs.record.copies} == {
        "failover_replica": RecordState.PRESENT, "primary": RecordState.ABSENT}
    assert rs.record.state is RecordState.PRESENT  # most identifying copy; no conflict between copies
    assert rs.record.deciding_copy.copy == "failover_replica"
    assert rs.record.conflicted_copies == ()


def test_copy_roles():
    assert copy_role("account_service") == copy_role("screenshot") == copy_role("customer_profiles") == PRIMARY
    assert copy_role("failover_replica") == "failover_replica"
    assert copy_role("support_replica") == "support_replica"


needs_dataset = pytest.mark.skipif(not REAL_DATASET.is_dir(), reason="participant dataset not present")


@needs_dataset
def test_account_5762_resolves_by_the_documented_rules(real_state):
    """plan 10.6: log ABSENT on 09-15 (evidence_01), console PRESENT on 09-26 (evidence_04), case_34."""
    sidx, audit_at = real_state, T("2026-09-27T13:00:00Z")
    rs = sidx.resource_state("account_5762", audit_at)
    primary = next(c for c in rs.record.copies if c.copy == PRIMARY)
    # The lookup (copy "account_service") and the console view (copy "screenshot") are both the
    # account service's primary copy, so they form one timeline instead of a conflict.
    sources = {m.winner.source_id for m in primary.timeline}
    assert {"evidence_01", "evidence_04"} <= sources
    assert primary.timeline[-1].transition == "resurrected"
    assert primary.timeline[-1].winner.source_id == "evidence_04"
    assert rs.record.state is RecordState.PRESENT
    assert primary.proof(audit_at).source_id == "evidence_04"
    assert any(d.startswith("unexplained_resurrected:primary") for d in rs.record.diagnostics)
    # Before the screenshot exists the same rules give ABSENT.
    assert sidx.resource_state("account_5762", T("2026-09-20T00:00:00Z")).record.state is RecordState.ABSENT


@pytest.fixture(scope="module")
def real_state():
    from audit.evidence.index import build_index
    from audit.identity import IdentityGraph
    from audit.io.loaders import load_dataset
    from audit.evidence.image_extract import ImageExtractor
    from audit.evidence.model import FileStatus
    from audit.llm.factory import make_task_client
    from conftest import REPO_ROOT

    ds = load_dataset(REAL_DATASET)
    graph = IdentityGraph.build(ds.user_identities, ds.user_audit_log)
    idx = build_index(ds.evidence_files, ds.system_activity, graph, image_extractor=ImageExtractor(make_task_client(REPO_ROOT, "image_extract")))
    if any(f.status is FileStatus.FAILED for f in idx.files):
        pytest.skip("screenshot answers not cached: run python code/evaluation/ai_eval.py first")
    kinds = {f.file_id: SourceKind(f.source_kind) for f in idx.files}
    return StateIndex.build(idx.observations, idx.coverage, ds.system_activity, kinds)


def test_proof_prefers_a_direct_capture_over_a_later_omission():
    """Iteration 1 regression: a 404 naming the resource beats a later empty-collection inference."""
    direct = obs("account_1", StateHint.ABSENT, "2026-09-15T09:00:00Z", source="evidence_9", kind=SourceKind.JSON_SERVICE_EXPORT)
    empty = CoverageScope("evidence_5", "account_service", "customer_profiles", "customer_profiles",
                          CoverageKind.EMPTY_COLLECTION, T("2026-09-15T12:00:00Z"), T("2026-09-15T12:00:00Z"), frozenset())
    sidx = build([direct], coverage=[empty], kinds={"evidence_5": SourceKind.JSON_BUNDLE})
    copy = sidx.resource_state("account_1", AUDIT).record.deciding_copy
    assert copy.timeline[-1].winner.source_id == "evidence_5"  # state timeline unchanged
    assert copy.proof(AUDIT).source_id == "evidence_9"
