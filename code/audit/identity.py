"""Temporal identity resolution (plan 4.2, 11.3).

The identity graph is built once from ``user_identities.csv`` (a current
snapshot) and ``user_audit_log.csv`` (field changes). It is user-agnostic and
read-only. Per case, ``IdentityResolver.resolve(ctx)`` returns a frozen
``IdentitySet`` describing the subject as of the case's ``audit_at``.

Model
-----
* Nodes are typed: ``user_id``, ``email``, ``email_hash``, ``phone``. Values
  are normalized (emails ``strip().lower()``, hashes lower-case hex, phones
  digits only); the original string is kept on the edge for reporting.
* An ``IdentityEdge`` says "user U held node N during [valid_from, valid_to)",
  with the source row that proves it (a snapshot row or an ``audit_id``).
  ``None`` bounds are open: no recorded change before / after.
* The snapshot is the state after the last audit change. Rolling back to
  ``audit_at`` is therefore a filter: an edge whose ``valid_from`` is later
  than ``audit_at`` was not yet held and is invisible. An audit change stamped
  exactly at ``audit_at`` is visible (inclusive cutoff, rule 12.4).
* Email hashes are recorded hashes (snapshot / audit rows) plus hashes derived
  as sha256(normalized email). Every recorded hash is checked against its
  email; mismatches are reported, never silently repaired.

Safety
------
* Traversal starts at the request email, follows email-change chains within
  a user (visited set, so cycles terminate) and never crosses into another
  user: an identifier held by more than one user at or before ``audit_at`` is
  a collision. It is reported and excluded from attribution keys, and if the
  request email itself collides the case is AMBIGUOUS and nothing is merged.
* Attribution keys for the D0 rule are user_id, email and email_hash. Phone is
  extracted for matching support but is never a sole attribution key.
* The resolver cache is keyed by (request email, audit_at), never by user_id.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

from audit.context import CaseContext
from audit.io.loaders import AuditLogEntry, UserIdentity, normalize_email
from audit.timeutil import is_visible


class IdType(str, Enum):
    USER_ID = "user_id"
    EMAIL = "email"
    EMAIL_HASH = "email_hash"
    PHONE = "phone"


# D0 attribution keys (spike decision): phone is extractable, not a sole key.
ATTRIBUTION_KEY_TYPES = frozenset({IdType.USER_ID, IdType.EMAIL, IdType.EMAIL_HASH})

# Audit-log field names that map to identifier types. Other fields are ignored.
_AUDIT_FIELDS = MappingProxyType(
    {"email": IdType.EMAIL, "email_hash": IdType.EMAIL_HASH, "phone": IdType.PHONE}
)

RESOLVED = "RESOLVED"
UNRESOLVED = "UNRESOLVED"  # request email belongs to no known user
AMBIGUOUS = "AMBIGUOUS"  # request email held by more than one user


def normalize_phone(value: str) -> str:
    return "".join(ch for ch in value if ch.isdigit())


def normalize_hash(value: str) -> str:
    return value.strip().lower()


def email_sha256(email: str) -> str:
    """Hash convention confirmed on all 850 identities: sha256(strip().lower())."""
    return hashlib.sha256(normalize_email(email).encode("utf-8")).hexdigest()


def normalize_value(kind: IdType, value: str) -> str:
    if kind is IdType.EMAIL:
        return normalize_email(value)
    if kind is IdType.EMAIL_HASH:
        return normalize_hash(value)
    if kind is IdType.PHONE:
        return normalize_phone(value)
    return value.strip()


@dataclass(frozen=True, order=True)
class IdNode:
    kind: IdType
    value: str  # normalized

    @classmethod
    def of(cls, kind: IdType, raw: str) -> "IdNode":
        return cls(kind, normalize_value(kind, raw))


@dataclass(frozen=True, order=True)
class Source:
    """Row that justifies an edge. ``table`` is snapshot, audit_log or derived."""

    table: str
    row_id: str  # user_id for snapshot rows, audit_id for audit rows

    def __str__(self) -> str:
        return self.row_id if self.table == "audit_log" else f"{self.table}:{self.row_id}"


@dataclass(frozen=True)
class IdentityEdge:
    user_id: str
    node: IdNode
    raw_value: str
    source: Source
    valid_from: datetime | None  # None: held since before any recorded change
    valid_to: datetime | None  # None: still held in the snapshot
    derived: bool = False  # True for hashes computed from an email

    def visible_at(self, audit_at: datetime) -> bool:
        return self.valid_from is None or is_visible(self.valid_from, audit_at)

    def current_at(self, audit_at: datetime) -> bool:
        return self.visible_at(audit_at) and (self.valid_to is None or self.valid_to > audit_at)


@dataclass(frozen=True)
class HashMismatch:
    user_id: str
    source: Source
    email: str  # normalized email the hash should belong to ('' if unpaired)
    recorded_hash: str
    expected_hash: str  # '' if no paired email row exists
    reason: str


@dataclass(frozen=True)
class ChainBreak:
    """Audit history that does not line up with itself or the snapshot."""

    user_id: str
    kind: IdType
    source: Source
    expected: str
    found: str


@dataclass(frozen=True)
class Collision:
    node: IdNode
    user_ids: tuple[str, ...]
    sources: tuple[Source, ...]


@dataclass(frozen=True)
class ResolvedIdentifier:
    node: IdNode
    user_id: str
    current: bool  # held at audit_at (False: historical only)
    sources: tuple[Source, ...]  # every row that justifies it, sorted
    is_attribution_key: bool


@dataclass(frozen=True)
class IdentitySet:
    """Immutable per-case view of the subject at ``audit_at``."""

    request_email: str
    audit_at: datetime
    status: str
    user_ids: tuple[str, ...]
    identifiers: tuple[ResolvedIdentifier, ...]
    collisions: tuple[Collision, ...]
    hash_mismatches: tuple[HashMismatch, ...]
    chain_breaks: tuple[ChainBreak, ...]
    ignored_future_edges: tuple[IdentityEdge, ...]  # changes after audit_at, rolled back
    _keys: frozenset[IdNode] = field(repr=False, compare=False, default=frozenset())

    @property
    def is_resolved(self) -> bool:
        return self.status == RESOLVED

    @property
    def has_historical(self) -> bool:
        return any(not i.current for i in self.identifiers)

    def attribution_keys(self) -> frozenset[IdNode]:
        """Identifiers that may attribute a resource on their own (D0 rule)."""
        return self._keys

    def is_attribution_key(self, kind: IdType, raw_value: str) -> bool:
        return IdNode.of(kind, raw_value) in self._keys

    def nodes(self, kind: IdType) -> tuple[IdNode, ...]:
        return tuple(sorted({i.node for i in self.identifiers if i.node.kind is kind}))

    def justify(self, node: IdNode) -> tuple[Source, ...]:
        for ident in self.identifiers:
            if ident.node == node:
                return ident.sources
        return ()


# --------------------------------------------------------------------------
# Graph construction
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class IdentityGraph:
    edges: tuple[IdentityEdge, ...]
    by_node: Mapping[IdNode, tuple[IdentityEdge, ...]]
    by_user: Mapping[str, tuple[IdentityEdge, ...]]
    # email -> (other email, user_id, audit_id, time) for every recorded change, both directions
    email_links: Mapping[IdNode, tuple[tuple[IdNode, str, str, datetime], ...]]
    hash_mismatches: tuple[HashMismatch, ...]
    chain_breaks: tuple[ChainBreak, ...]

    @classmethod
    def build(cls, identities: Iterable[UserIdentity], audit_log: Iterable[AuditLogEntry]) -> "IdentityGraph":
        identities = tuple(identities)
        changes: dict[tuple[str, IdType], list[AuditLogEntry]] = defaultdict(list)
        for entry in audit_log:
            kind = _AUDIT_FIELDS.get(entry.field_name)
            if kind is not None:
                changes[(entry.user_id, kind)].append(entry)
        for key in changes:
            changes[key].sort(key=lambda e: (e.event_time, e.audit_id))

        edges: list[IdentityEdge] = []
        breaks: list[ChainBreak] = []
        snapshot_users = {ident.user_id for ident in identities}
        for ident in identities:
            uid = ident.user_id
            edges.append(IdentityEdge(uid, IdNode(IdType.USER_ID, uid), uid, Source("snapshot", uid), None, None))
            for kind, raw in ((IdType.EMAIL, ident.email_raw), (IdType.EMAIL_HASH, ident.email_hash),
                              (IdType.PHONE, ident.phone)):
                edges.extend(_field_edges(uid, kind, raw, changes.get((uid, kind), []), breaks))
        # Audit rows for users missing from the snapshot still describe real holdings.
        for (uid, kind), entries in sorted(changes.items(), key=lambda kv: (kv[0][0], kv[0][1].value)):
            if uid not in snapshot_users:
                edges.extend(_field_edges(uid, kind, None, entries, breaks))

        derived = [
            IdentityEdge(e.user_id, IdNode(IdType.EMAIL_HASH, email_sha256(e.node.value)), e.node.value,
                         Source("derived", str(e.source)), e.valid_from, e.valid_to, derived=True)
            for e in edges if e.node.kind is IdType.EMAIL
        ]
        edges.extend(derived)
        edges.sort(key=_edge_sort_key)

        by_node: dict[IdNode, list[IdentityEdge]] = defaultdict(list)
        by_user: dict[str, list[IdentityEdge]] = defaultdict(list)
        for edge in edges:
            by_node[edge.node].append(edge)
            by_user[edge.user_id].append(edge)

        links: dict[IdNode, list[tuple[IdNode, str, str, datetime]]] = defaultdict(list)
        for (uid, kind), entries in changes.items():
            if kind is IdType.EMAIL:
                for e in entries:
                    old, new = IdNode(IdType.EMAIL, e.old_value_norm), IdNode(IdType.EMAIL, e.new_value_norm)
                    links[old].append((new, uid, e.audit_id, e.event_time))
                    links[new].append((old, uid, e.audit_id, e.event_time))

        return cls(
            edges=tuple(edges),
            by_node=MappingProxyType({k: tuple(v) for k, v in by_node.items()}),
            by_user=MappingProxyType({k: tuple(v) for k, v in by_user.items()}),
            email_links=MappingProxyType({k: tuple(sorted(v, key=lambda t: (t[3], t[2]))) for k, v in links.items()}),
            hash_mismatches=tuple(_verify_hashes(identities, changes)),
            chain_breaks=tuple(breaks),
        )

    def global_collisions(self) -> tuple[Collision, ...]:
        """Nodes held by more than one user at any time (time-independent view)."""
        return tuple(c for node in sorted(self.by_node) if (c := self._collision(node, None)) is not None)

    def _collision(self, node: IdNode, audit_at: datetime | None) -> Collision | None:
        held = [e for e in self.by_node.get(node, ()) if audit_at is None or e.visible_at(audit_at)]
        users = tuple(sorted({e.user_id for e in held}))
        if len(users) < 2:
            return None
        return Collision(node, users, tuple(sorted({e.source for e in held})))


def _edge_sort_key(e: IdentityEdge):
    return (e.user_id, e.node, e.source, e.valid_from.isoformat() if e.valid_from else "")


def _field_edges(uid: str, kind: IdType, snapshot_raw: str | None, entries: Sequence[AuditLogEntry],
                 breaks: list[ChainBreak]) -> list[IdentityEdge]:
    """Turn one user's history for one field into validity intervals."""
    out: list[IdentityEdge] = []
    prev_time: datetime | None = None
    prev_new: str | None = None
    for i, entry in enumerate(entries):
        old = normalize_value(kind, entry.old_value)
        new = normalize_value(kind, entry.new_value)
        if prev_new is not None and old != prev_new:
            breaks.append(ChainBreak(uid, kind, Source("audit_log", entry.audit_id), prev_new, old))
        src = Source("audit_log", entry.audit_id)
        out.append(IdentityEdge(uid, IdNode(kind, old), entry.old_value, src, prev_time, entry.event_time))
        nxt = entries[i + 1].event_time if i + 1 < len(entries) else None
        out.append(IdentityEdge(uid, IdNode(kind, new), entry.new_value, src, entry.event_time, nxt))
        prev_time, prev_new = entry.event_time, new
    if snapshot_raw is not None:
        snap = normalize_value(kind, snapshot_raw)
        if prev_new is not None and snap != prev_new:
            breaks.append(ChainBreak(uid, kind, Source("snapshot", uid), prev_new, snap))
        out.append(IdentityEdge(uid, IdNode(kind, snap), snapshot_raw, Source("snapshot", uid), prev_time, None))
    return [e for e in out if e.node.value]


def _verify_hashes(identities: Sequence[UserIdentity],
                   changes: Mapping[tuple[str, IdType], Sequence[AuditLogEntry]]) -> list[HashMismatch]:
    out: list[HashMismatch] = []
    for ident in identities:
        expected = email_sha256(ident.email)
        recorded = normalize_hash(ident.email_hash)
        if recorded != expected:
            out.append(HashMismatch(ident.user_id, Source("snapshot", ident.user_id), ident.email, recorded,
                                    expected, "snapshot hash != sha256(email)"))
    for (uid, kind), entries in sorted(changes.items(), key=lambda kv: (kv[0][0], kv[0][1].value)):
        if kind is not IdType.EMAIL_HASH:
            continue
        email_rows = {e.event_time: e for e in changes.get((uid, IdType.EMAIL), ())}
        for h in entries:
            src = Source("audit_log", h.audit_id)
            email_row = email_rows.get(h.event_time)
            if email_row is None:
                out.append(HashMismatch(uid, src, "", normalize_hash(h.new_value), "",
                                        "hash change without an email change at the same time"))
                continue
            for side, email, recorded in (("old", email_row.old_value_norm, h.old_value),
                                          ("new", email_row.new_value_norm, h.new_value)):
                expected = email_sha256(email)
                if normalize_hash(recorded) != expected:
                    out.append(HashMismatch(uid, src, email, normalize_hash(recorded), expected,
                                            f"{side} hash != sha256({side} email {email_row.audit_id})"))
    return out


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------


class IdentityResolver:
    """Resolves cases against a read-only graph. Cache key: (email, audit_at)."""

    def __init__(self, graph: IdentityGraph):
        self._graph = graph
        self._cache: dict[tuple[str, datetime], IdentitySet] = {}

    @property
    def graph(self) -> IdentityGraph:
        return self._graph

    def resolve(self, ctx: CaseContext) -> IdentitySet:
        key = (normalize_email(ctx.email), ctx.audit_at)
        cached = self._cache.get(key)
        if cached is None:
            cached = resolve_email(self._graph, key[0], key[1])
            self._cache[key] = cached
        return cached


def resolve(ctx: CaseContext, graph: IdentityGraph) -> IdentitySet:
    """Uncached convenience wrapper."""
    return resolve_email(graph, ctx.email, ctx.audit_at)


def resolve_email(graph: IdentityGraph, email: str, audit_at: datetime) -> IdentitySet:
    request_node = IdNode.of(IdType.EMAIL, email)
    future = tuple(e for e in graph.edges if not e.visible_at(audit_at))

    # The subject is whoever held the request email at or before audit_at.
    holders = sorted({e.user_id for e in graph.by_node.get(request_node, ()) if e.visible_at(audit_at)})
    if len(holders) != 1:
        collision = graph._collision(request_node, audit_at)
        return IdentitySet(
            request_email=request_node.value, audit_at=audit_at,
            status=UNRESOLVED if not holders else AMBIGUOUS, user_ids=tuple(holders), identifiers=(),
            collisions=(collision,) if collision else (), hash_mismatches=(), chain_breaks=(),
            ignored_future_edges=(),
        )

    uid = holders[0]
    chain = set(_email_chain(graph, request_node, uid, audit_at))
    grouped: dict[IdNode, list[IdentityEdge]] = defaultdict(list)
    for edge in graph.by_user.get(uid, ()):
        if edge.visible_at(audit_at):
            grouped[edge.node].append(edge)
    # Every email of the subject must be reachable through its own change chain;
    # an unreachable one means the history does not line up and is reported.
    unreachable = sorted(n for n in grouped if n.kind is IdType.EMAIL and n not in chain)

    collisions: dict[IdNode, Collision] = {}

    identifiers: list[ResolvedIdentifier] = []
    for node in sorted(grouped):
        held = grouped[node]
        collision = graph._collision(node, audit_at)
        if collision is not None:
            collisions[node] = collision
        identifiers.append(ResolvedIdentifier(
            node=node,
            user_id=uid,
            current=any(e.current_at(audit_at) for e in held),
            sources=tuple(sorted({e.source for e in held})),
            is_attribution_key=node.kind in ATTRIBUTION_KEY_TYPES and collision is None,
        ))

    return IdentitySet(
        request_email=request_node.value,
        audit_at=audit_at,
        status=RESOLVED,
        user_ids=(uid,),
        identifiers=tuple(identifiers),
        collisions=tuple(collisions[n] for n in sorted(collisions)),
        hash_mismatches=tuple(m for m in graph.hash_mismatches if m.user_id == uid),
        chain_breaks=tuple(b for b in graph.chain_breaks if b.user_id == uid) + tuple(
            ChainBreak(uid, IdType.EMAIL, Source("snapshot", uid), request_node.value, n.value) for n in unreachable),
        ignored_future_edges=tuple(e for e in future if e.user_id == uid),
        _keys=frozenset(i.node for i in identifiers if i.is_attribution_key),
    )


def _email_chain(graph: IdentityGraph, start: IdNode, user_id: str, audit_at: datetime) -> tuple[IdNode, ...]:
    """Emails reachable from ``start`` through ``user_id``'s own changes visible at audit_at.

    The visited set makes cycles (a -> b -> a) terminate. Links recorded for a
    different user are never followed, and a node held by another user is not
    expanded, so the walk cannot leak into someone else's identity.
    """
    seen = {start}
    frontier = [start]
    while frontier:
        node = frontier.pop()
        if graph._collision(node, audit_at) is not None:
            continue
        for other, owner, _audit_id, when in graph.email_links.get(node, ()):
            if owner == user_id and other not in seen and is_visible(when, audit_at):
                seen.add(other)
                frontier.append(other)
    return tuple(sorted(seen))


# --------------------------------------------------------------------------
# Coverage report
# --------------------------------------------------------------------------


def coverage(resolver: IdentityResolver, contexts: Iterable[CaseContext]) -> dict:
    contexts = tuple(contexts)
    sets = [(ctx.case_id, resolver.resolve(ctx)) for ctx in contexts]
    graph = resolver.graph
    return {
        "requests": len(sets),
        "resolved_exactly_one_user": sum(1 for _, s in sets if s.status == RESOLVED),
        "unresolved": sorted(c for c, s in sets if s.status == UNRESOLVED),
        "ambiguous": sorted(c for c, s in sets if s.status == AMBIGUOUS),
        "with_historical_identifiers": sum(1 for _, s in sets if s.has_historical),
        "with_historical_email": sum(1 for _, s in sets
                                     if any(not i.current and i.node.kind is IdType.EMAIL for i in s.identifiers)),
        "request_email_is_historical": sum(1 for _, s in sets if s.is_resolved and not any(
            i.current for i in s.identifiers if i.node == IdNode(IdType.EMAIL, s.request_email))),
        "multi_hop_email_chains": sorted(c for c, s in sets if len(s.nodes(IdType.EMAIL)) > 2),
        "cases_with_collisions": sorted(c for c, s in sets if s.collisions),
        "cases_with_future_changes_ignored": sorted(c for c, s in sets if s.ignored_future_edges),
        "global_collisions": len(graph.global_collisions()),
        "hash_mismatches": len(graph.hash_mismatches),
        "chain_breaks": len(graph.chain_breaks),
    }
