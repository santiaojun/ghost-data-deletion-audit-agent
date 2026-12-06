"""Attribution under R-A with D0 + D3c (Prompt 7)."""

from __future__ import annotations

from audit.attribution import (
    EXCLUDED_AMBIGUOUS,
    EXCLUDED_CONFLICTED,
    EXCLUDED_REJECTED,
    KEPT_IDENTIFIER,
    KEPT_LINEAGE,
    attribute,
    trail_windows,
)
from audit.context import CaseContext
from audit.evidence.index import build_index
from audit.identity import IdentityGraph, email_sha256, resolve_email
from audit.io.loaders import ActivityEvent, UserIdentity
from audit.timeutil import parse_ts

T = parse_ts
USERS = [UserIdentity(u, u, e, e, "+1 555 0100", email_sha256(e), T("2026-01-01T00:00:00Z"))
         for u, e in (("user_1", "a@x.com"), ("user_2", "b@x.com"))]


def ev(aid, at, etype, rid, details, source="deletion_worker"):
    return ActivityEvent(aid, T(at), etype, source, "x", rid, "SUCCESS", details)


ACTIVITY = (
    ev("activity_1", "2026-09-01T00:00:00Z", "LINK_RESOURCE_IDENTITY", "account_1",
       "Data catalog linked account_1 (account_1) to a@x.com and user_1.", "data_catalog"),
    ev("activity_2", "2026-09-02T00:00:00Z", "SYNC_RECORD", "data_flow_1",
       "Active connector repopulated downstream resource account_1.", "integration_service"),
    ev("activity_3", "2026-09-05T10:00:00Z", "CHECK_DATA_FLOW", "data_flow_1", "remains enabled"),
    ev("activity_4", "2026-09-05T10:01:00Z", "DELETE_RECORD", "search_9", "completed"),
    ev("activity_5", "2026-09-01T00:00:00Z", "LINK_RESOURCE_IDENTITY", "account_2",
       "Data catalog linked account_2 (account_2) to b@x.com and user_2.", "data_catalog"),
    ev("activity_6", "2026-09-05T10:02:00Z", "DELETE_RECORD", "account_2", "completed"),
    ev("activity_7", "2026-09-01T00:00:00Z", "LINK_RESOURCE_IDENTITY", "marketing_1",
       "Data catalog linked marketing_1 (marketing_1) to a@x.com and user_1.", "data_catalog"),
    ev("activity_8", "2026-09-01T00:00:00Z", "LINK_RESOURCE_IDENTITY", "marketing_1",
       "Data catalog linked marketing_1 (marketing_1) to b@x.com and user_2.", "data_catalog"),
    ev("activity_9", "2026-09-07T00:00:00Z", "DELETE_RECORD", "search_8", "after the window"),
)


def setup(audit_at="2026-09-10T00:00:00Z"):
    graph = IdentityGraph.build(USERS, ())
    index = build_index([], ACTIVITY, graph)
    ctx = CaseContext("case_x", "a@x.com", T(audit_at), T("2026-09-05T00:00:00Z"), T("2026-09-06T00:00:00Z"),
                      "Please delete my account.")
    windows = trail_windows([ctx], ACTIVITY)
    identity = resolve_email(graph, ctx.email, ctx.audit_at)
    return attribute(ctx, identity, index, graph, ACTIVITY, windows)


def test_identifier_kept_conflict_excluded():
    a = setup()
    kept = {k.resource_id: k.method for k in a.kept}
    assert kept["account_1"] == KEPT_IDENTIFIER
    excluded = {e.resource_id: e.status for e in a.excluded}
    assert excluded["marketing_1"] == EXCLUDED_CONFLICTED


def test_trail_candidate_kept_only_with_lineage_corroboration():
    a = setup()
    kept = {k.resource_id: k for k in a.kept}
    assert kept["data_flow_1"].method == KEPT_LINEAGE
    assert set(kept["data_flow_1"].sources) == {"activity_2", "activity_3"}
    excluded = {e.resource_id: e for e in a.excluded}
    assert excluded["search_9"].status == EXCLUDED_AMBIGUOUS
    assert excluded["search_9"].candidate_cases == ("case_x",)


def test_trail_candidate_of_another_user_is_rejected():
    excluded = {e.resource_id: e for e in setup().excluded}
    assert excluded["account_2"].status == EXCLUDED_REJECTED and "user_2" in excluded["account_2"].detail


def test_activity_outside_the_window_is_not_a_candidate():
    a = setup()
    assert "search_8" not in {k.resource_id for k in a.kept} | {e.resource_id for e in a.excluded}


def test_attribution_respects_audit_at():
    a = setup(audit_at="2026-08-31T23:59:59Z")  # the catalog link is recorded one second later
    assert "account_1" not in {k.resource_id for k in a.kept}


def test_conflict_and_category_use_only_links_visible_at_audit_at():
    """Regression (metamorphic post-audit events): a later catalog link to another person must not
    retroactively make a resource conflicted or change its category."""
    late_link = ev("activity_20", "2026-09-20T00:00:00Z", "LINK_RESOURCE_IDENTITY", "account_1",
                   "Data catalog linked account_1 (account_1) to b@x.com and user_2.", "data_catalog")
    graph = IdentityGraph.build(USERS, ())
    index = build_index([], ACTIVITY + (late_link,), graph)
    assert index.conflict_at("account_1", T("2026-09-21T00:00:00Z")) is not None
    assert index.conflict_at("account_1", T("2026-09-10T00:00:00Z")) is None
    ctx = CaseContext("case_x", "a@x.com", T("2026-09-10T00:00:00Z"), T("2026-09-05T00:00:00Z"),
                      T("2026-09-06T00:00:00Z"), "Please delete my account.")
    a = attribute(ctx, resolve_email(graph, ctx.email, ctx.audit_at), index, graph, ACTIVITY + (late_link,),
                  trail_windows([ctx], ACTIVITY))
    assert "account_1" in {k.resource_id for k in a.kept}
    assert index.category_at("account_1", T("2026-08-01T00:00:00Z")).category == "UNDETERMINED"
