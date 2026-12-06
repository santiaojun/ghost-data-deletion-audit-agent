"""Identity resolution: temporal graph, chains, hashes, collisions, isolation."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import datetime

import pytest

from audit.context import CaseContext, build_case_context
from audit.identity import (
    AMBIGUOUS,
    RESOLVED,
    UNRESOLVED,
    IdentityGraph,
    IdentityResolver,
    IdNode,
    IdType,
    Source,
    coverage,
    email_sha256,
    resolve,
)
from audit.io.loaders import AuditLogEntry, UserIdentity, load_dataset, normalize_email
from audit.timeutil import parse_ts

from conftest import REAL_DATASET

T = parse_ts


def ident(uid: str, email: str, phone: str = "+1 555 0100", email_hash: str | None = None) -> UserIdentity:
    return UserIdentity(
        user_id=uid, name=f"Name {uid}", email_raw=email, email=normalize_email(email), phone=phone,
        email_hash=email_sha256(email) if email_hash is None else email_hash,
        updated_at=T("2026-01-01T00:00:00Z"),
    )


def change(aid: str, uid: str, when: str, field: str, old: str, new: str) -> AuditLogEntry:
    norm = normalize_email if field == "email" else str.strip
    return AuditLogEntry(aid, uid, T(when), field, old, new, norm(old), norm(new))


def email_change(aid: str, uid: str, when: str, old: str, new: str) -> list[AuditLogEntry]:
    """An email change and its paired hash change, as the real audit log records them."""
    return [change(aid, uid, when, "email", old, new),
            change(aid + "h", uid, when, "email_hash", email_sha256(old), email_sha256(new))]


def ctx(email: str, audit_at: str = "2026-09-01T00:00:00Z", case_id: str = "case_x") -> CaseContext:
    ts = T(audit_at)
    return CaseContext(case_id, normalize_email(email), ts, ts, ts, "Please delete my account.")


def emails(s) -> dict[str, bool]:
    return {i.node.value: i.current for i in s.identifiers if i.node.kind is IdType.EMAIL}


@pytest.fixture
def chain_graph() -> IdentityGraph:
    # user_a: a1 -> a2 (2026-02-01) -> a3 (2026-05-01); user_b unrelated.
    log = (email_change("audit_1", "user_a", "2026-02-01T00:00:00Z", "a1@x.com", "a2@x.com")
           + email_change("audit_2", "user_a", "2026-05-01T00:00:00Z", "a2@x.com", "a3@x.com"))
    return IdentityGraph.build([ident("user_a", "a3@x.com"), ident("user_b", "b@x.com", "+1 555 0200")], log)


# ---------------------------------------------------------------- basic lookup


def test_current_email(chain_graph):
    s = resolve(ctx("b@x.com"), chain_graph)
    assert s.status == RESOLVED and s.user_ids == ("user_b",)
    assert emails(s) == {"b@x.com": True}
    assert not s.has_historical
    assert s.justify(IdNode(IdType.EMAIL, "b@x.com")) == (Source("snapshot", "user_b"),)


def test_historical_email_resolves_to_user_and_current_email(chain_graph):
    s = resolve(ctx("a1@x.com"), chain_graph)
    assert s.user_ids == ("user_a",)
    assert emails(s) == {"a1@x.com": False, "a2@x.com": False, "a3@x.com": True}
    assert s.has_historical
    assert IdNode(IdType.EMAIL, "a1@x.com") in s.attribution_keys()
    # every identifier carries the row that justifies it
    assert str(s.justify(IdNode(IdType.EMAIL, "a1@x.com"))[0]) == "audit_1"


def test_uppercase_request_email(chain_graph):
    assert resolve(ctx("  A3@X.COM "), chain_graph) == resolve(ctx("a3@x.com"), chain_graph)
    s = resolve(ctx("A2@X.Com"), chain_graph)
    assert s.status == RESOLVED and s.request_email == "a2@x.com"


def test_two_hop_chain_from_any_link(chain_graph):
    for start in ("a1@x.com", "a2@x.com", "a3@x.com"):
        s = resolve(ctx(start), chain_graph)
        assert set(emails(s)) == {"a1@x.com", "a2@x.com", "a3@x.com"}
        hashes = {n.value for n in s.nodes(IdType.EMAIL_HASH)}
        assert hashes == {email_sha256(e) for e in ("a1@x.com", "a2@x.com", "a3@x.com")}


def test_email_cycle_terminates():
    log = (email_change("audit_1", "user_c", "2026-01-01T00:00:00Z", "c1@x.com", "c2@x.com")
           + email_change("audit_2", "user_c", "2026-02-01T00:00:00Z", "c2@x.com", "c1@x.com"))
    g = IdentityGraph.build([ident("user_c", "c1@x.com")], log)
    s = resolve(ctx("c2@x.com"), g)
    assert s.status == RESOLVED and emails(s) == {"c1@x.com": True, "c2@x.com": False}
    # c1 is held in two intervals; both sources are kept on one identifier
    srcs = {str(x) for x in s.justify(IdNode(IdType.EMAIL, "c1@x.com"))}
    assert {"audit_1", "audit_2", "snapshot:user_c"} <= srcs


def test_unknown_email_is_unresolved(chain_graph):
    s = resolve(ctx("nobody@x.com"), chain_graph)
    assert s.status == UNRESOLVED and s.user_ids == () and s.attribution_keys() == frozenset()


# ---------------------------------------------------------------- time rollback


def test_audit_change_after_audit_at_is_ignored(chain_graph):
    # audit_at between the two changes: a3 did not exist yet, a2 was current.
    s = resolve(ctx("a1@x.com", "2026-03-01T00:00:00Z"), chain_graph)
    assert emails(s) == {"a1@x.com": False, "a2@x.com": True}
    assert IdNode(IdType.EMAIL_HASH, email_sha256("a3@x.com")) not in s.attribution_keys()
    assert {str(e.source) for e in s.ignored_future_edges} >= {"audit_2", "snapshot:user_a"}


def test_future_email_cannot_be_used_as_request_key(chain_graph):
    # The request names an email the user only adopted after audit_at.
    s = resolve(ctx("a3@x.com", "2026-03-01T00:00:00Z"), chain_graph)
    assert s.status == UNRESOLVED


def test_change_exactly_at_audit_at_is_visible(chain_graph):
    s = resolve(ctx("a1@x.com", "2026-05-01T00:00:00Z"), chain_graph)
    assert emails(s) == {"a1@x.com": False, "a2@x.com": False, "a3@x.com": True}
    s = resolve(ctx("a1@x.com", "2026-04-30T23:59:59Z"), chain_graph)
    assert "a3@x.com" not in emails(s)


def test_before_any_change_only_original_email(chain_graph):
    s = resolve(ctx("a1@x.com", "2026-01-15T00:00:00Z"), chain_graph)
    assert emails(s) == {"a1@x.com": True}
    assert not s.has_historical


# ---------------------------------------------------------------- hashes


def test_hash_recomputed_and_consistent(chain_graph):
    assert chain_graph.hash_mismatches == ()
    s = resolve(ctx("a3@x.com"), chain_graph)
    node = IdNode(IdType.EMAIL_HASH, email_sha256("a3@x.com"))
    # recorded (snapshot / audit) and derived sources both justify the hash
    tables = {x.table for x in s.justify(node)}
    assert {"snapshot", "audit_log", "derived"} <= tables


def test_hash_mismatch_reported_not_assumed():
    bad = "0" * 64
    log = [change("audit_1", "user_d", "2026-01-01T00:00:00Z", "email", "d0@x.com", "d1@x.com"),
           change("audit_2", "user_d", "2026-01-01T00:00:00Z", "email_hash", email_sha256("d0@x.com"), bad),
           change("audit_3", "user_d", "2026-03-01T00:00:00Z", "email_hash", bad, email_sha256("d1@x.com"))]
    g = IdentityGraph.build([ident("user_d", "d1@x.com", email_hash="F" * 64)], log)
    reasons = {(str(m.source), m.reason.split(" ")[0]) for m in g.hash_mismatches}
    assert ("snapshot:user_d", "snapshot") in reasons
    assert ("audit_2", "new") in reasons
    assert ("audit_3", "hash") in reasons  # unpaired hash change
    s = resolve(ctx("d1@x.com"), g)
    assert {str(m.source) for m in s.hash_mismatches} == {"snapshot:user_d", "audit_2", "audit_3"}
    # the recorded wrong hash is still a recorded identifier; the correct one is derived
    assert IdNode(IdType.EMAIL_HASH, "f" * 64) in s.attribution_keys()
    assert IdNode(IdType.EMAIL_HASH, email_sha256("d1@x.com")) in s.attribution_keys()


# ---------------------------------------------------------------- collisions


def test_shared_phone_flagged_not_merged():
    g = IdentityGraph.build([ident("user_e", "e@x.com", "+44 7700 900111"),
                             ident("user_f", "f@x.com", "+44 (7700) 900-111")], [])
    s = resolve(ctx("e@x.com"), g)
    assert s.user_ids == ("user_e",)
    assert "f@x.com" not in emails(s)
    assert [c.user_ids for c in s.collisions] == [("user_e", "user_f")]
    assert IdNode(IdType.PHONE, "447700900111") not in s.attribution_keys()


def test_email_held_by_two_users_is_ambiguous_and_not_merged():
    log = email_change("audit_1", "user_g", "2026-01-01T00:00:00Z", "shared@x.com", "g@x.com")
    g = IdentityGraph.build([ident("user_g", "g@x.com", "+1 555 0301"), ident("user_h", "shared@x.com", "+1 555 0302")], log)
    s = resolve(ctx("shared@x.com"), g)
    assert s.status == AMBIGUOUS
    assert s.user_ids == ("user_g", "user_h")
    assert s.identifiers == () and s.attribution_keys() == frozenset()
    assert s.collisions[0].node == IdNode(IdType.EMAIL, "shared@x.com")
    # resolving the other user's own email works, but the shared email is not a key for it
    s = resolve(ctx("g@x.com"), g)
    assert s.status == RESOLVED and s.user_ids == ("user_g",)
    assert IdNode(IdType.EMAIL, "shared@x.com") not in s.attribution_keys()
    assert IdNode(IdType.EMAIL, "g@x.com") in s.attribution_keys()
    assert len(g.global_collisions()) == 2  # the email and its derived hash


def test_chain_does_not_cross_into_other_user():
    # user_i: i1 -> i2. user_j also held i2 and changed it to j1 (reuse).
    log = (email_change("audit_1", "user_i", "2026-01-01T00:00:00Z", "i1@x.com", "i2@x.com")
           + email_change("audit_2", "user_j", "2026-03-01T00:00:00Z", "i2@x.com", "j1@x.com"))
    g = IdentityGraph.build([ident("user_i", "i2@x.com"), ident("user_j", "j1@x.com")], log)
    s = resolve(ctx("i1@x.com"), g)
    assert s.status == RESOLVED and s.user_ids == ("user_i",)
    assert "j1@x.com" not in emails(s)
    assert IdNode(IdType.EMAIL, "i1@x.com") in s.attribution_keys()
    assert IdNode(IdType.EMAIL, "i2@x.com") not in s.attribution_keys()  # collided: flagged, not merged
    assert IdNode(IdType.EMAIL, "i2@x.com") in {c.node for c in s.collisions}
    assert resolve(ctx("i2@x.com"), g).status == AMBIGUOUS


# ---------------------------------------------------------------- keys and immutability


def test_phone_alone_is_not_an_attribution_key(chain_graph):
    s = resolve(ctx("b@x.com"), chain_graph)
    phone = IdNode(IdType.PHONE, "15550200")
    assert phone in {i.node for i in s.identifiers}
    assert phone not in s.attribution_keys()
    assert not s.is_attribution_key(IdType.PHONE, "+1 555 0200")
    assert s.is_attribution_key(IdType.EMAIL, "B@X.com")
    assert s.is_attribution_key(IdType.USER_ID, "user_b")
    assert {n.kind for n in s.attribution_keys()} == {IdType.USER_ID, IdType.EMAIL, IdType.EMAIL_HASH}


def test_identity_set_is_frozen(chain_graph):
    s = resolve(ctx("a1@x.com"), chain_graph)
    with pytest.raises(FrozenInstanceError):
        s.status = AMBIGUOUS  # type: ignore[misc]
    assert isinstance(s.identifiers, tuple) and isinstance(s.attribution_keys(), frozenset)


def test_cache_key_includes_audit_at(chain_graph):
    r = IdentityResolver(chain_graph)
    early = r.resolve(ctx("a1@x.com", "2026-03-01T00:00:00Z", "case_1"))
    late = r.resolve(ctx("a1@x.com", "2026-09-01T00:00:00Z", "case_2"))
    assert "a3@x.com" not in emails(early) and "a3@x.com" in emails(late)
    assert r.resolve(ctx("a1@x.com", "2026-03-01T00:00:00Z", "case_1")) == early


# ---------------------------------------------------------------- real dataset

needs_dataset = pytest.mark.skipif(not REAL_DATASET.is_dir(), reason="participant dataset not present")


@pytest.fixture(scope="module")
def real():
    ds = load_dataset(REAL_DATASET)
    graph = IdentityGraph.build(ds.user_identities, ds.user_audit_log)
    requests = {r.case_id: r for r in ds.deletion_requests + ds.sample_deletion_requests}
    return ds, graph, requests


@needs_dataset
def test_case_33_and_52_resolve_independently(real):
    _, graph, requests = real
    c33, c52 = build_case_context(requests["case_33"]), build_case_context(requests["case_52"])
    assert c33.email == c52.email and c33.audit_at != c52.audit_at
    alone33 = IdentityResolver(graph).resolve(c33)
    alone52 = IdentityResolver(graph).resolve(c52)
    shared = IdentityResolver(graph)
    seq = [shared.resolve(c33), shared.resolve(c52), shared.resolve(c33)]
    assert seq[0] == alone33 and seq[2] == alone33 and seq[1] == alone52
    assert alone33.user_ids == alone52.user_ids == ("user_18",)
    assert alone33.audit_at == c33.audit_at and alone52.audit_at == c52.audit_at


@needs_dataset
def test_real_two_hop_chains(real):
    _, graph, requests = real
    for case_id, user_id in (("case_10", "user_10"), ("case_37", "user_35")):
        s = resolve(build_case_context(requests[case_id]), graph)
        assert s.user_ids == (user_id,)
        assert len(s.nodes(IdType.EMAIL)) == 3


@needs_dataset
def test_real_coverage(real):
    ds, graph, _ = real
    report = coverage(IdentityResolver(graph), [build_case_context(r) for r in ds.deletion_requests])
    assert report["requests"] == 518
    assert report["resolved_exactly_one_user"] == 518
    assert report["hash_mismatches"] == 0 and report["global_collisions"] == 0
    assert report["chain_breaks"] == 0
    assert report["request_email_is_historical"] == 100


@needs_dataset
def test_real_rollback_still_applies(real):
    # No real subject changed identifiers after its audit_at; check the filter
    # on a real user by pretending the audit happened before user_10's 2nd change.
    _, graph, requests = real
    c = build_case_context(requests["case_10"])
    early = replace(c, audit_at=T("2026-01-01T00:00:00Z"))
    s = resolve(early, graph)
    assert "n.petrescu@yahoo.com" not in emails(s)
    assert emails(s).get("nadia.petrescu@yahoo.com") is True
