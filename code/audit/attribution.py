"""Resource attribution under output rule R-A with D0 + D3c (plan 10.4, approved 2026-10-24).

* D0: a resource is kept when a usable record (own time <= audit_at) links it
  to the subject by an attribution key (user_id, current or historical email,
  email hash). ``EvidenceIndex.attributing_observations`` applies the gate.
* D3c: a ``deletion_worker`` activity on a resource inside the case window
  [requested_at, reported_at] (and <= audit_at) is only a candidate. It is
  kept when a lineage edge recorded at or before audit_at ties it to a D0
  resource of the same case, and rejected when a usable record links it to
  a different registered user. A window match alone never keeps a resource.
* Resources whose attribution is CONFLICTED (identifiers of more than one
  person) are excluded, as are uncorroborated and rejected candidates.

Excluded resources never reach the planner; each one is written to the
diagnostics ledger with its method, status and candidate cases.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from audit.context import CaseContext
from audit.evidence.index import EvidenceIndex
from audit.evidence.model import CANONICAL_SYSTEMS, Observation, namespace_system
from audit.gates import is_record_usable
from audit.identity import ATTRIBUTION_KEY_TYPES, IdentityGraph, IdentitySet, IdNode
from audit.io.loaders import ActivityEvent

TRAIL_SOURCE = "deletion_worker"

KEPT_IDENTIFIER = "identifier"  # D0
KEPT_LINEAGE = "trail+lineage"  # D3c
EXCLUDED_CONFLICTED = "conflicted"
EXCLUDED_AMBIGUOUS = "ambiguous"  # trail candidate without corroboration
EXCLUDED_REJECTED = "rejected"  # trail candidate linked to a different user


@dataclass(frozen=True)
class KeptResource:
    resource_id: str
    system_id: str
    method: str
    sources: tuple[str, ...]  # attribution sources (file / activity ids)


@dataclass(frozen=True)
class ExcludedResource:
    resource_id: str
    method: str
    status: str
    detail: str
    candidate_cases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Attribution:
    kept: tuple[KeptResource, ...]
    excluded: tuple[ExcludedResource, ...]

    def kept_ids(self) -> frozenset[str]:
        return frozenset(k.resource_id for k in self.kept)


def owning_system(resource_id: str, observations: Iterable[Observation]) -> str:
    """Canonical system named by the observations (most frequent), else the resource namespace."""
    counts = Counter(o.system_id for o in observations if o.system_id in CANONICAL_SYSTEMS)
    if counts:
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return namespace_system(resource_id)


def trail_windows(contexts: Iterable[CaseContext], activity: Sequence[ActivityEvent]) -> Mapping[str, tuple[str, ...]]:
    """activity_id -> case_ids whose window [requested_at, reported_at] (<= audit_at) contains it."""
    trail = sorted((a for a in activity if a.source_system == TRAIL_SOURCE), key=lambda a: a.event_time)
    out: dict[str, list[str]] = {}
    for ctx in contexts:
        for a in trail:
            if ctx.requested_at <= a.event_time <= ctx.reported_at and is_record_usable(a.event_time, ctx.audit_at):
                out.setdefault(a.activity_id, []).append(ctx.case_id)
    return {k: tuple(sorted(set(v))) for k, v in out.items()}


def attribute(ctx: CaseContext, identity: IdentitySet, index: EvidenceIndex, graph: IdentityGraph,
              activity: Sequence[ActivityEvent], windows: Mapping[str, tuple[str, ...]]) -> Attribution:
    audit_at = ctx.audit_at
    attributed = index.attributing_observations(identity)
    kept: list[KeptResource] = []
    excluded: list[ExcludedResource] = []
    d0: set[str] = set()
    for rid, obs in attributed.items():
        conflict = index.conflict_at(rid, audit_at)
        if conflict is not None:
            excluded.append(ExcludedResource(rid, KEPT_IDENTIFIER, EXCLUDED_CONFLICTED,
                                             "identifiers of more than one person: "
                                             + " | ".join(",".join(g) for g in conflict.groups)))
            continue
        d0.add(rid)
        kept.append(KeptResource(rid, owning_system(rid, index.by_resource.get(rid, ())), KEPT_IDENTIFIER,
                                 tuple(sorted({o.source_id for o in obs}))))

    subject = set(identity.user_ids)
    seen: set[str] = set()
    for a in sorted(activity, key=lambda a: (a.event_time, a.activity_id)):
        if a.source_system != TRAIL_SOURCE or ctx.case_id not in windows.get(a.activity_id, ()):
            continue
        rid = a.resource_id
        if rid in d0 or rid in seen or index.conflict_at(rid, audit_at) is not None:
            continue
        seen.add(rid)
        cases = windows.get(a.activity_id, ())
        others = _other_users(rid, index, graph, subject, audit_at)
        if others:
            excluded.append(ExcludedResource(rid, "trail", EXCLUDED_REJECTED,
                                             f"{a.activity_id}; linked to {','.join(others)}", cases))
            continue
        edges = [e for e in index.lineage_by_resource.get(rid, ())
                 if is_record_usable(e.record_time, audit_at)
                 and ({e.upstream, e.downstream} - {rid}) & d0]
        if edges:
            kept.append(KeptResource(rid, owning_system(rid, index.by_resource.get(rid, ())), KEPT_LINEAGE,
                                     tuple(sorted({a.activity_id} | {e.source_id for e in edges}))))
        else:
            excluded.append(ExcludedResource(rid, "trail", EXCLUDED_AMBIGUOUS,
                                             f"{a.activity_id} {a.event_type}; window only, no corroboration", cases))
    kept.sort(key=lambda k: (k.system_id, k.resource_id))
    excluded.sort(key=lambda e: (e.resource_id, e.status))
    return Attribution(tuple(kept), tuple(excluded))


def _other_users(rid: str, index: EvidenceIndex, graph: IdentityGraph, subject: set[str], audit_at) -> tuple[str, ...]:
    users: set[str] = set()
    for o in index.by_resource.get(rid, ()):
        if not is_record_usable(o.record_time, audit_at):
            continue
        for h in o.identifiers_found:
            if h.kind in ATTRIBUTION_KEY_TYPES:
                users.update(e.user_id for e in graph.by_node.get(IdNode(h.kind, h.value), ()) if e.visible_at(audit_at))
    return tuple(sorted(users - subject))
