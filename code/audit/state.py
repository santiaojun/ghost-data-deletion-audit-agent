"""State reconstruction at a case's audit_at (Prompt 6, plan 11.4 / 11.5 / 12).

Internal states only; nothing here is written to output.csv.

* Record:  UNKNOWN / PRESENT / ABSENT / REDACTED / ANONYMIZED / CONFLICTED
* Flow:    UNKNOWN / ACTIVE / DISABLED / CONFLICTED      (DISABLED -> ACTIVE allowed)
* Restore: UNKNOWN / RESTORABLE / BLOCKED / CONFLICTED   (BLOCKED -> RESTORABLE allowed)

Rules (plan Section 12, "State reconstruction rules"):

1. Gates. A state observation is usable when its own record time is
   <= audit_at; it can be cited only when its file's manifest time is also
   <= audit_at (``audit.gates``). Activity rows after audit_at are ignored.
2. Claims. Activity rows never set a state. A SUCCESS row proposes a
   transition (delete -> ABSENT, connector repopulation -> PRESENT, ...);
   only an evidence observation confirms it. Claims are used to explain
   transitions and are reported when nothing confirms them.
3. Omission. A capture that does not list a resource proves ABSENT only for
   the same copy, and only when it is TARGETED or an explicitly empty
   collection (``CoverageScope.proves_absent``). Wide or listed-only captures
   say nothing about resources they omit.
4. Copies. Each (system, copy role) is reconstructed separately. Tables or
   services named as replicas are their own copies; every other view of a
   system (service lookups, consoles, documents, bundles, inventories,
   ledgers, primary tables) is the system's primary copy. Different copies
   never conflict with each other.
5. Conflict resolution inside one copy, in this order:
   a. visible at audit_at (gate 1);
   b. covers the resource: a direct mention, or an omission that rule 3
      accepts; anything else is not an observation of this copy;
   c. finer capture time: each observation is placed at the finest time it
      carries (log line > record > snapshot > file);
   d. later capture for the same copy wins;
   e. equal times: higher source-kind rank wins, then the smaller source_id.
   Two observations that tie on all of these and disagree make the copy
   CONFLICTED (diagnostic ``same_source_contradiction``). CSV row order never
   matters: observations are sorted on these keys before resolution.
6. Identical observations (same source, copy, state, time, exposure) are
   counted once.
7. Any transition between observed states is legal; ``*_TRANSITIONS`` label
   each one and name the claim kinds that can explain it. A transition with
   no explaining claim in between is still applied (evidence wins) and is
   reported as ``unexplained_<label>``.
8. Across copies the most identifying state is reported (PRESENT > REDACTED
   > ANONYMIZED > ABSENT; ACTIVE > DISABLED; RESTORABLE > BLOCKED).

The proof of a copy's state is the latest citable observation of the final
run of that state (the observations since the last change). Evidence from
before a later change never proves the current state.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

from audit.evidence.model import CoverageScope, Observation, SourceKind, StateHint, namespace_system
from audit.gates import is_citable, is_record_usable
from audit.identity import IdType
from audit.io.loaders import ActivityEvent


class RecordState(str, Enum):
    UNKNOWN = "UNKNOWN"
    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    REDACTED = "REDACTED"  # present; only the stable user_id remains
    ANONYMIZED = "ANONYMIZED"  # present; nothing links it to a person
    CONFLICTED = "CONFLICTED"


class FlowState(str, Enum):
    UNKNOWN = "UNKNOWN"
    ACTIVE = "ACTIVE"
    DISABLED = "DISABLED"
    CONFLICTED = "CONFLICTED"


class RestoreState(str, Enum):
    UNKNOWN = "UNKNOWN"
    RESTORABLE = "RESTORABLE"
    BLOCKED = "BLOCKED"
    CONFLICTED = "CONFLICTED"


class Axis(str, Enum):
    RECORD = "record"
    FLOW = "flow"
    RESTORE = "restore"


AXIS_STATES = MappingProxyType({Axis.RECORD: RecordState, Axis.FLOW: FlowState, Axis.RESTORE: RestoreState})

# Claim kinds (see ``claims_from_activity``).
DELETE, REDACT, ANONYMIZE = "delete", "redact", "anonymize"
SYNC, RESTORE, REPLICATION, INDEX, CREATE = "sync", "restore", "replication", "index", "create"
DISABLE, CHECK_ENABLED, BLOCK, CHECK_RESTORABLE = "disable", "check_enabled", "block", "check_restorable"
RECREATION = (SYNC, RESTORE, REPLICATION, INDEX, CREATE)


@dataclass(frozen=True)
class Transition:
    label: str
    explained_by: tuple[str, ...]  # claim kinds that can cause it


# Transition tables (data). Every pair of distinct observed states is legal;
# the first observation of a copy is UNKNOWN -> X ("first_observation").
R = RecordState
RECORD_TRANSITIONS: Mapping[tuple[RecordState, RecordState], Transition] = MappingProxyType({
    (R.PRESENT, R.ABSENT): Transition("deleted", (DELETE,)),
    (R.PRESENT, R.REDACTED): Transition("redacted", (REDACT,)),
    (R.PRESENT, R.ANONYMIZED): Transition("anonymized", (ANONYMIZE,)),
    (R.REDACTED, R.ABSENT): Transition("deleted", (DELETE,)),
    (R.REDACTED, R.ANONYMIZED): Transition("anonymized", (ANONYMIZE,)),
    (R.ANONYMIZED, R.ABSENT): Transition("deleted", (DELETE,)),
    (R.ABSENT, R.PRESENT): Transition("resurrected", RECREATION),
    (R.ABSENT, R.REDACTED): Transition("recreated_redacted", RECREATION),
    (R.ABSENT, R.ANONYMIZED): Transition("recreated_anonymized", RECREATION + (ANONYMIZE,)),
    (R.REDACTED, R.PRESENT): Transition("reidentified", RECREATION),
    (R.ANONYMIZED, R.PRESENT): Transition("reidentified", RECREATION),
    (R.ANONYMIZED, R.REDACTED): Transition("relinked", RECREATION),
})
F = FlowState
FLOW_TRANSITIONS: Mapping[tuple[FlowState, FlowState], Transition] = MappingProxyType({
    (F.ACTIVE, F.DISABLED): Transition("disabled", (DISABLE,)),
    (F.DISABLED, F.ACTIVE): Transition("reenabled", (CHECK_ENABLED, SYNC)),
})
S = RestoreState
RESTORE_TRANSITIONS: Mapping[tuple[RestoreState, RestoreState], Transition] = MappingProxyType({
    (S.RESTORABLE, S.BLOCKED): Transition("blocked", (BLOCK,)),
    (S.BLOCKED, S.RESTORABLE): Transition("reopened", (CHECK_RESTORABLE, RESTORE)),
})
del R, F, S
TRANSITIONS = MappingProxyType({Axis.RECORD: RECORD_TRANSITIONS, Axis.FLOW: FLOW_TRANSITIONS,
                                Axis.RESTORE: RESTORE_TRANSITIONS})
FIRST_OBSERVATION = "first_observation"

# Rule 5e: higher rank wins a same-time tie (raw dumps over derived reports).
SOURCE_KIND_RANK: Mapping[SourceKind, int] = MappingProxyType({
    SourceKind.SQL_NARROW: 9, SourceKind.SQL_REPLICA: 9, SourceKind.SQL_INVENTORY: 8,
    SourceKind.JSON_BUNDLE: 7, SourceKind.JSON_COLLECTION: 7, SourceKind.JSON_SERVICE_EXPORT: 6,
    SourceKind.JSON_LEDGER: 5, SourceKind.TXT_LEDGER: 5, SourceKind.LOG: 4, SourceKind.PDF: 3,
    SourceKind.IMAGE: 2, SourceKind.ACTIVITY: 0,
})

# Rule 8: most identifying first.
RECORD_SEVERITY = (RecordState.PRESENT, RecordState.REDACTED, RecordState.ANONYMIZED, RecordState.ABSENT)
FLOW_SEVERITY = (FlowState.ACTIVE, FlowState.DISABLED)
RESTORE_SEVERITY = (RestoreState.RESTORABLE, RestoreState.BLOCKED)
SEVERITY = MappingProxyType({Axis.RECORD: RECORD_SEVERITY, Axis.FLOW: FLOW_SEVERITY, Axis.RESTORE: RESTORE_SEVERITY})

PRIMARY = "primary"
DIRECT_IDENTIFIERS = frozenset({"name", "email", "phone", "email_hash"})
UNSPECIFIED = "unspecified"  # an explicit IDENTIFIABLE signal without field detail
_ID_GROUP = MappingProxyType({IdType.EMAIL: "email", IdType.EMAIL_HASH: "email_hash", IdType.PHONE: "phone"})


def copy_role(copy: str) -> str:
    """Rule 4: replica tables/services are their own copies; every other view is the primary copy."""
    return copy if "replica" in copy.lower() else PRIMARY


# --------------------------------------------------------------------------
# Normalized observations and claims
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class StateObs:
    """One state observation of one copy, normalized for the state machine."""

    resource_id: str
    axis: Axis
    copy: str  # copy role
    state: Enum
    time: datetime  # finest time available (rule 5c)
    manifest_time: datetime
    source_id: str
    source_kind: SourceKind
    locator: str
    direct: bool  # False: absence derived from a targeted / empty capture (rule 3)
    exposure: frozenset[str] | None = None  # direct identifier groups visible; None = fields not shown
    stable_ref: bool = False  # a user_id is visible

    @property
    def existence_only(self) -> bool:
        """Record present, identifying fields not shown: compatible with PRESENT, REDACTED and ANONYMIZED."""
        return self.axis is Axis.RECORD and self.state is RecordState.PRESENT and self.exposure is None

    def dedupe_key(self) -> tuple:
        return (self.source_id, self.axis.value, self.copy, self.state.value, self.time, self.exposure,
                self.stable_ref, self.direct)

    def citable(self, audit_at: datetime) -> bool:
        return is_citable(self.manifest_time, audit_at)


@dataclass(frozen=True)
class Claim:
    """An activity row's proposed transition. Never sets a state."""

    activity_id: str
    resource_id: str
    axis: Axis
    kind: str
    proposed: Enum | None  # None when the row reports FAILED / PARTIAL
    time: datetime
    reported_result: str


_REPOPULATED = re.compile(r"repopulated downstream resource (?P<rid>\w+)")
_CHECKPOINT = re.compile(r"Replication worker reported its final checkpoint")


def claims_from_activity(events: Iterable[ActivityEvent]) -> tuple[Claim, ...]:
    """Proposed transitions from activity rows (global, case-independent)."""
    out: list[Claim] = []
    for ev in events:
        rid, et, ok = ev.resource_id, ev.event_type, ev.reported_result == "SUCCESS"

        def add(axis: Axis, kind: str, state: Enum, resource: str = rid) -> None:
            out.append(Claim(ev.activity_id, resource, axis, kind, state if ok else None, ev.event_time,
                             ev.reported_result))

        if et == "DELETE_RECORD":
            add(Axis.RECORD, DELETE, RecordState.ABSENT)
        elif et == "REDACT_RECORD":
            add(Axis.RECORD, REDACT, RecordState.REDACTED)
        elif et == "ANONYMIZE_RECORD":
            add(Axis.RECORD, ANONYMIZE, RecordState.ANONYMIZED)
        elif et in ("SYNC_RECORD", "RESTORE_BACKUP"):
            m = _REPOPULATED.search(ev.details)
            if m:  # the flow / backup recreated a downstream resource
                add(Axis.RECORD, SYNC if et == "SYNC_RECORD" else RESTORE, RecordState.PRESENT, m.group("rid"))
                if et == "SYNC_RECORD":
                    add(Axis.FLOW, SYNC, FlowState.ACTIVE)  # the connector itself was running
            elif _CHECKPOINT.search(ev.details):
                add(Axis.RECORD, REPLICATION, RecordState.PRESENT)
            else:
                add(Axis.RECORD, SYNC, RecordState.PRESENT)
        elif et == "INDEX_RECORD":
            add(Axis.RECORD, INDEX, RecordState.PRESENT)
        elif et in ("CREATE_EXPORT", "REFRESH_CACHE", "SEND_EMAIL", "RETAIN_RECORD"):
            add(Axis.RECORD, CREATE, RecordState.PRESENT)
        elif et == "DISABLE_DATA_FLOW":
            add(Axis.FLOW, DISABLE, FlowState.DISABLED)
        elif et == "CHECK_DATA_FLOW":
            add(Axis.FLOW, CHECK_ENABLED, FlowState.ACTIVE)
        elif et == "BLOCK_RESTORE":
            add(Axis.RESTORE, BLOCK, RestoreState.BLOCKED)
        elif et == "CHECK_RESTORE_ACCESS":
            add(Axis.RESTORE, CHECK_RESTORABLE, RestoreState.RESTORABLE)
    out.sort(key=lambda c: (c.resource_id, c.time, c.activity_id))
    return tuple(out)


def record_state_of(obs: Observation) -> tuple[RecordState, frozenset[str] | None, bool] | None:
    """Policy-independent record state shown by one observation, with its exposure."""
    hint = obs.state_hint
    stable_ref = any(h.kind is IdType.USER_ID for h in obs.identifiers_found)
    if hint is StateHint.ABSENT:
        return RecordState.ABSENT, None, False
    if hint is StateHint.REDACTED:
        return RecordState.REDACTED, frozenset(), stable_ref
    if hint is StateHint.ANONYMIZED:
        return RecordState.ANONYMIZED, frozenset(), False
    if hint is StateHint.IDENTIFIABLE:
        groups = _direct_groups(obs) or frozenset({UNSPECIFIED})
        return RecordState.PRESENT, groups, stable_ref
    if hint in (StateHint.PRESENT, StateHint.FLOW_ACTIVE, StateHint.FLOW_DISABLED, StateHint.RESTORE_ALLOWED,
                StateHint.RESTORE_BLOCKED):
        groups = _direct_groups(obs)
        if obs.pii_fields_present is None and not groups:
            return RecordState.PRESENT, None, stable_ref  # present, identifying fields not shown
        if groups:
            return RecordState.PRESENT, groups, stable_ref
        if stable_ref:
            return RecordState.REDACTED, frozenset(), True
        return RecordState.ANONYMIZED, frozenset(), False
    return None


def _direct_groups(obs: Observation) -> frozenset[str]:
    groups = set(obs.pii_fields_present or ())
    groups.update(_ID_GROUP[h.kind] for h in obs.identifiers_found if h.kind in _ID_GROUP)
    return frozenset(groups & DIRECT_IDENTIFIERS)


def normalize(obs: Observation) -> tuple[StateObs, ...]:
    """State observations carried by one evidence observation (none for activity rows)."""
    if obs.source_kind is SourceKind.ACTIVITY or obs.state_hint is None:
        return ()
    common = dict(resource_id=obs.resource_id, copy=copy_role(obs.copy), time=obs.record_time,
                  manifest_time=obs.manifest_time, source_id=obs.source_id, source_kind=obs.source_kind,
                  locator=obs.locator, direct=True)
    out: list[StateObs] = []
    hint = obs.state_hint
    if hint in (StateHint.FLOW_ACTIVE, StateHint.FLOW_DISABLED):
        out.append(StateObs(axis=Axis.FLOW, state=FlowState.ACTIVE if hint is StateHint.FLOW_ACTIVE
                            else FlowState.DISABLED, **common))
    elif hint in (StateHint.RESTORE_ALLOWED, StateHint.RESTORE_BLOCKED):
        out.append(StateObs(axis=Axis.RESTORE, state=RestoreState.RESTORABLE if hint is StateHint.RESTORE_ALLOWED
                            else RestoreState.BLOCKED, **common))
    rec = record_state_of(obs)
    if rec is not None:
        state, exposure, stable_ref = rec
        out.append(StateObs(axis=Axis.RECORD, state=state, exposure=exposure, stable_ref=stable_ref, **common))
    return tuple(out)


def omission_obs(scope: CoverageScope, resource_id: str, source_kind: SourceKind) -> StateObs:
    """Rule 3: ABSENT in the scope's copy, derived from a targeted or empty capture."""
    return StateObs(resource_id=resource_id, axis=Axis.RECORD, copy=copy_role(scope.copy),
                    state=RecordState.ABSENT, time=scope.capture_time, manifest_time=scope.manifest_time,
                    source_id=scope.source_id, source_kind=source_kind, direct=False,
                    locator=f"omitted from {scope.kind.value} capture {scope.system_id}/{scope.copy}")


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------

_PRESENT_LIKE = frozenset({RecordState.PRESENT, RecordState.REDACTED, RecordState.ANONYMIZED})


@dataclass(frozen=True)
class Moment:
    """One instant of a copy's timeline after same-time resolution."""

    time: datetime
    state: Enum  # effective state (an existence-only moment keeps a previous present-like state)
    winner: StateObs | None  # None when the moment is CONFLICTED
    transition: str  # label from the transition table, "unchanged", "conflict" or FIRST_OBSERVATION
    explained_by: tuple[str, ...] = ()  # activity ids of claims that explain the transition


@dataclass(frozen=True)
class CopyState:
    resource_id: str
    axis: Axis
    copy: str
    state: Enum
    timeline: tuple[Moment, ...]
    final_run: tuple[StateObs, ...]  # usable observations consistent with the final state since it began
    observations: int  # after dedupe
    duplicates: int
    diagnostics: tuple[str, ...]

    @property
    def decided_at(self) -> datetime:
        return self.timeline[-1].time

    @property
    def exposure(self) -> frozenset[str] | None:
        """Direct identifier groups shown in the final run (None: no observation shows the fields)."""
        known = [o.exposure for o in self.final_run if o.exposure is not None]
        return frozenset().union(*known) if known else None

    def proof(self, audit_at: datetime, informative: bool = False) -> StateObs | None:
        """Citable proof from the final run (``informative``: it shows the fields).

        A capture that names the resource is preferred over an absence inferred from
        omission; within each kind the latest observation wins.
        """
        cands = [o for o in self.final_run if o.citable(audit_at) and not (informative and o.existence_only)]
        return sorted(cands, key=lambda o: (o.direct, _sort_key(o)))[-1] if cands else None


@dataclass(frozen=True)
class AxisState:
    axis: Axis
    state: Enum
    copies: tuple[CopyState, ...]
    deciding_copy: CopyState | None  # a copy in ``state``: citable first, then primary, then latest
    conflicted_copies: tuple[str, ...]
    pending_claims: tuple[Claim, ...]  # claims after the decision proposing another state
    diagnostics: tuple[str, ...]

    @property
    def known(self) -> bool:
        return self.state.value not in ("UNKNOWN", "CONFLICTED")

    def holders(self) -> tuple[CopyState, ...]:
        """Copies whose final state is the reported state."""
        return tuple(c for c in self.copies if c.state == self.state)


@dataclass(frozen=True)
class ResourceState:
    resource_id: str
    system_id: str
    record: AxisState
    flow: AxisState
    restore: AxisState

    def axis(self, axis: Axis) -> AxisState:
        return {Axis.RECORD: self.record, Axis.FLOW: self.flow, Axis.RESTORE: self.restore}[axis]

    @property
    def diagnostics(self) -> tuple[str, ...]:
        return self.record.diagnostics + self.flow.diagnostics + self.restore.diagnostics


def _rank(o: StateObs) -> int:
    return SOURCE_KIND_RANK.get(o.source_kind, 0)


class _Desc:
    """Wraps a string so that sorting places larger strings first."""

    __slots__ = ("v",)

    def __init__(self, v: str):
        self.v = v

    def __lt__(self, other: "_Desc") -> bool:
        return self.v > other.v

    def __gt__(self, other: "_Desc") -> bool:
        return self.v < other.v

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Desc) and self.v == other.v


def _sort_key(o: StateObs) -> tuple:
    # Ascending precedence (rules 5c-5e): the last element wins. Within equal (time, rank) the smaller
    # source_id must win, so it sorts last. Locator and state only make the order total.
    return (o.time, _rank(o), _Desc(o.source_id), o.locator, o.state.value)


def _compatible(a: StateObs, b: StateObs) -> bool:
    """Same state, or an existence-only observation next to any present-like state."""
    if a.state == b.state:
        return True
    return (a.existence_only and b.state in _PRESENT_LIKE) or (b.existence_only and a.state in _PRESENT_LIKE)


def _resolve_instant(group: Sequence[StateObs], copy: str, diags: list[str]) -> StateObs | None:
    """Same-time observations of one copy -> the winning observation, or None when CONFLICTED.

    Informative observations win over existence-only ones at the same instant
    (they agree on presence and add the fields).
    """
    informative = [o for o in group if not o.existence_only]
    winner = (informative or list(group))[-1]
    rivals = [o for o in group if not _compatible(o, winner)]
    if any((_rank(o), o.source_id) == (_rank(winner), winner.source_id) for o in rivals):
        diags.append(f"same_source_contradiction:{copy}:{winner.source_id}@{winner.time.isoformat()}")
        return None
    if rivals:
        diags.append(f"same_time_contradiction_resolved:{copy}:{winner.source_id} over "
                     + ",".join(sorted({o.source_id for o in rivals})))
    return winner


def resolve_copy(resource_id: str, axis: Axis, copy: str, observations: Sequence[StateObs],
                 claims: Sequence[Claim], audit_at: datetime) -> CopyState:
    states = AXIS_STATES[axis]
    diags: list[str] = []
    usable = [o for o in observations if is_record_usable(o.time, audit_at)]  # rule 5a
    unique: dict[tuple, StateObs] = {}
    for o in sorted(usable, key=_sort_key):  # rule 6
        unique.setdefault(o.dedupe_key(), o)
    obs = sorted(unique.values(), key=_sort_key)
    duplicates = len(usable) - len(obs)
    if not obs:
        return CopyState(resource_id, axis, copy, states.UNKNOWN, (), (), 0, duplicates, ())

    groups: list[list[StateObs]] = []
    for o in obs:
        if groups and groups[-1][0].time == o.time:
            groups[-1].append(o)
        else:
            groups.append([o])

    table = TRANSITIONS[axis]
    timeline: list[Moment] = []
    prev_state, prev_time = None, None
    for group in groups:
        t = group[0].time
        winner = _resolve_instant(group, copy, diags)
        if winner is None:
            state = states.CONFLICTED
        elif winner.existence_only and prev_state in _PRESENT_LIKE:
            state = prev_state  # existence confirmed; the fields seen earlier still describe the record
        else:
            state = winner.state
        if prev_state is None:
            label, explained = FIRST_OBSERVATION, ()
        elif state == prev_state:
            label, explained = "unchanged", ()
        elif state.value == "CONFLICTED" or prev_state.value == "CONFLICTED":
            label, explained = "conflict", ()
        else:
            tr = table[(prev_state, state)]
            label = tr.label
            explained = tuple(c.activity_id for c in claims
                              if c.kind in tr.explained_by and c.proposed == state and prev_time < c.time <= t)
            if not explained:
                diags.append(f"unexplained_{tr.label}:{copy}:{prev_state.value}->{state.value}@{t.isoformat()}")
        timeline.append(Moment(t, state, winner, label, explained))
        prev_state, prev_time = state, t

    final = timeline[-1].state
    run_start = timeline[-1].time
    for m in reversed(timeline):
        if m.state != final:
            break
        run_start = m.time
    final_run: tuple[StateObs, ...] = ()
    if final.value != "CONFLICTED":
        final_run = tuple(o for o in obs if o.time >= run_start and (
            o.state == final or (o.existence_only and final in _PRESENT_LIKE)))
    return CopyState(resource_id, axis, copy, final, tuple(timeline), final_run, len(obs), duplicates,
                     tuple(diags))


def resolve_axis(resource_id: str, axis: Axis, observations: Sequence[StateObs], claims: Sequence[Claim],
                 audit_at: datetime) -> AxisState:
    states = AXIS_STATES[axis]
    by_copy: dict[str, list[StateObs]] = {}
    for o in observations:
        if o.axis is axis and o.resource_id == resource_id:
            by_copy.setdefault(o.copy, []).append(o)
    axis_claims = tuple(c for c in claims if c.axis is axis and c.resource_id == resource_id
                        and is_record_usable(c.time, audit_at))
    copies = tuple(c for c in (resolve_copy(resource_id, axis, copy, by_copy[copy], axis_claims, audit_at)
                               for copy in sorted(by_copy)) if c.timeline)
    diags = [d for c in copies for d in c.diagnostics]
    conflicted = tuple(c.copy for c in copies if c.state.value == "CONFLICTED")
    clean = [c for c in copies if c.state.value != "CONFLICTED"]
    if conflicted:
        diags.append(f"conflicted_copies:{','.join(conflicted)}")
    if not clean:
        state = states.CONFLICTED if conflicted else states.UNKNOWN
        pending = tuple(c for c in axis_claims if c.proposed is not None)
        diags.extend(f"unconfirmed_claim:{c.activity_id}:{c.kind}->{c.proposed.value}" for c in pending)
        return AxisState(axis, state, copies, None, conflicted, pending, tuple(diags))

    order = SEVERITY[axis]
    worst = min(clean, key=lambda c: order.index(c.state)).state
    holders = sorted((c for c in clean if c.state == worst),
                     key=lambda c: (c.proof(audit_at) is not None, c.copy == PRIMARY, c.decided_at, _Desc(c.copy)))
    deciding = holders[-1]
    pending = tuple(c for c in axis_claims if c.proposed is not None and c.proposed != worst
                    and c.time > deciding.decided_at)
    diags.extend(f"unconfirmed_claim:{c.activity_id}:{c.kind}->{c.proposed.value}" for c in pending)
    return AxisState(axis, worst, copies, deciding, conflicted, pending, tuple(diags))


@dataclass(frozen=True)
class StateIndex:
    """Global, read-only inputs of the state machine (built once per run, no case state)."""

    by_resource: Mapping[str, tuple[StateObs, ...]]
    coverage: tuple[tuple[CoverageScope, SourceKind], ...]
    claims_by_resource: Mapping[str, tuple[Claim, ...]]

    @classmethod
    def build(cls, observations: Iterable[Observation], coverage: Iterable[CoverageScope],
              activity: Iterable[ActivityEvent], source_kinds: Mapping[str, SourceKind]) -> "StateIndex":
        """``source_kinds`` maps each file_id to its parsed shape (rank of omission-derived observations)."""
        by_resource: dict[str, list[StateObs]] = {}
        for obs in observations:
            for so in normalize(obs):
                by_resource.setdefault(so.resource_id, []).append(so)
        claims: dict[str, list[Claim]] = {}
        for c in claims_from_activity(activity):
            claims.setdefault(c.resource_id, []).append(c)
        return cls(
            by_resource=MappingProxyType({k: tuple(sorted(v, key=_sort_key)) for k, v in sorted(by_resource.items())}),
            coverage=tuple((s, source_kinds[s.source_id]) for s in coverage),
            claims_by_resource=MappingProxyType({k: tuple(v) for k, v in sorted(claims.items())}),
        )

    def observations_for(self, resource_id: str) -> tuple[StateObs, ...]:
        system = namespace_system(resource_id)
        omitted = tuple(omission_obs(s, resource_id, kind) for s, kind in self.coverage
                        if s.system_id == system and s.proves_absent(resource_id))
        return self.by_resource.get(resource_id, ()) + omitted

    def claims_for(self, resource_id: str) -> tuple[Claim, ...]:
        return self.claims_by_resource.get(resource_id, ())

    def resource_state(self, resource_id: str, audit_at: datetime, system_id: str = "") -> ResourceState:
        obs = self.observations_for(resource_id)
        claims = self.claims_for(resource_id)
        return ResourceState(
            resource_id=resource_id,
            system_id=system_id or namespace_system(resource_id),
            record=resolve_axis(resource_id, Axis.RECORD, obs, claims, audit_at),
            flow=resolve_axis(resource_id, Axis.FLOW, obs, claims, audit_at),
            restore=resolve_axis(resource_id, Axis.RESTORE, obs, claims, audit_at),
        )


def transition_table_markdown() -> str:
    """The transition tables as a Markdown table (copied into plan.md Section 12)."""
    lines = ["| Axis | From | To | Label | Explained by claim kinds |", "|---|---|---|---|---|"]
    for axis, table in TRANSITIONS.items():
        for (a, b), tr in table.items():
            lines.append(f"| {axis.value} | {a.value} | {b.value} | {tr.label} | {', '.join(tr.explained_by)} |")
    return "\n".join(lines)
