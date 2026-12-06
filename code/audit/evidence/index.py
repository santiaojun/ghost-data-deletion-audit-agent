"""Global, read-only evidence index (plan 11.8, Prompt 4).

Built once per run from the manifest and the activity stream:

* every manifest file ends PARSED, DEFERRED_TO_VLM (screenshots, Prompt 5)
  or FAILED(reason); one bad file never affects another;
* ``by_identifier`` and ``by_resource`` map to observations; lineage edges,
  coverage scopes and alias links are kept with their provenance;
* a resource linked to more than one registered user by attribution
  observations is CONFLICTED (both links kept, never resolved silently);
* each resource gets one data category, or UNDETERMINED / CONFLICTED with
  every candidate listed.

The index holds no case-specific state. Per-case questions take the case's
``IdentitySet`` (which carries ``audit_at``) and apply the record-time gate
then; the citation gate stays with the planner.

Parsed files are cached under ``<repo>/.cache/evidence/`` keyed by file id,
content sha256, parser version and manifest time. The cache holds pickles
this program wrote itself; delete the directory to force a cold run.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Iterable, Mapping, Sequence

from audit.evidence.activity import activity_facts
from audit.evidence.logs import log_observations
from audit.evidence.model import (
    UNDETERMINED,
    CoverageScope,
    FileResult,
    FileStatus,
    LineageEdge,
    AliasLink,
    Observation,
    SourceKind,
    StateHint,
    UnresourcedMention,
    category_for_namespace,
    is_weak_basis,
    namespace_system,
)
from audit.evidence.pdf import PdfEvidenceError, parse_pdf
from audit.evidence.records import RecordEvidenceError, parse_json, parse_txt
from audit.evidence.sql import SqlEvidenceError, parse_sql
from audit.gates import is_record_usable
from audit.identity import ATTRIBUTION_KEY_TYPES, IdentityGraph, IdentitySet, IdNode, IdType
from audit.io.loaders import ActivityEvent, EvidenceFile
from audit.paths import cache_root

PARSER_VERSION = "5"
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})

# Errors a parser may raise on bad input. Anything else is a bug and propagates.
PARSE_ERRORS = (SqlEvidenceError, RecordEvidenceError, PdfEvidenceError, sqlite3.Error, ValueError, KeyError,
                TypeError, IndexError, AttributeError, OSError)


# --------------------------------------------------------------------------
# Per-file parsing
# --------------------------------------------------------------------------


# Screenshot extractor: (file, bytes, sha256) -> FileResult. Supplied by the caller
# (audit.evidence.image_extract.ImageExtractor); without one, images are DEFERRED.
ImageExtractorFn = Callable[[EvidenceFile, bytes, str], FileResult]


def parse_file(ef: EvidenceFile, image_extractor: ImageExtractorFn | None = None) -> FileResult:
    path = ef.abs_path
    suffix = path.suffix.lower()
    try:
        data = path.read_bytes()
    except OSError as exc:
        return FileResult(ef.file_id, ef.file_path, "none", FileStatus.FAILED, f"cannot read file: {exc}")
    sha = hashlib.sha256(data).hexdigest()
    if suffix in IMAGE_SUFFIXES:
        if image_extractor is None:
            return FileResult(ef.file_id, ef.file_path, "image", FileStatus.DEFERRED_TO_VLM,
                              "screenshot: no vision model configured", content_sha256=sha)
        return image_extractor(ef, data, sha)
    parser = {".sql": "sql", ".json": "json", ".txt": "txt", ".log": "log", ".pdf": "pdf"}.get(suffix)
    if parser is None:
        return FileResult(ef.file_id, ef.file_path, "none", FileStatus.FAILED,
                          f"unsupported extension {suffix!r}", content_sha256=sha)
    try:
        return _parse(ef, parser, data, sha)
    except PARSE_ERRORS as exc:
        return FileResult(ef.file_id, ef.file_path, parser, FileStatus.FAILED, f"{type(exc).__name__}: {exc}",
                          content_sha256=sha)


def _parse(ef: EvidenceFile, parser: str, data: bytes, sha: str) -> FileResult:
    mt = ef.captured_at
    common = dict(file_id=ef.file_id, file_path=ef.file_path, parser=parser, status=FileStatus.PARSED,
                  content_sha256=sha)
    if parser == "pdf":
        kind, obs, unresourced, undecided, _text = parse_pdf(ef.file_id, data, mt)
        return FileResult(**common, observations=tuple(obs), unresourced=tuple(unresourced),
                          undecided_categories=tuple(undecided), units=1, source_kind=kind.value)
    text = data.decode("utf-8")
    if parser == "sql":
        kind, obs, cov, lineage, undecided, units = parse_sql(ef.file_id, text, mt)
        return FileResult(**common, observations=tuple(obs), coverage=tuple(cov), lineage=tuple(lineage),
                          undecided_categories=tuple(undecided), units=units, source_kind=kind.value)
    if parser == "json":
        kind, obs, cov, undecided, units = parse_json(ef.file_id, text, mt)
        return FileResult(**common, observations=tuple(obs), coverage=tuple(cov),
                          undecided_categories=tuple(undecided), units=units, source_kind=kind.value)
    if parser == "txt":
        kind, obs, cov, line_status, units = parse_txt(ef.file_id, text, mt)
        return FileResult(**common, observations=tuple(obs), coverage=tuple(cov), line_status=tuple(line_status),
                          units=units, source_kind=kind.value)
    result = log_observations(ef.file_id, text, mt)
    undecided = [o.locator for o in result.observations if o.data_category == UNDETERMINED]
    return FileResult(**common, observations=result.observations, line_status=result.line_status,
                      undecided_categories=tuple(undecided), units=len(result.lines), source_kind="log")


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------


def _cache_path(cache_dir: Path, ef: EvidenceFile, sha: str) -> Path:
    stamp = ef.captured_at.strftime("%Y%m%dT%H%M%S")
    return cache_dir / f"{ef.file_id}_{sha[:24]}_v{PARSER_VERSION}_{stamp}.pickle"


def parse_file_cached(ef: EvidenceFile, cache_dir: Path | None,
                      image_extractor: ImageExtractorFn | None = None) -> FileResult:
    if ef.abs_path.suffix.lower() in IMAGE_SUFFIXES:
        # Screenshot results depend on model and prompt; the LLM response cache owns them.
        return parse_file(ef, image_extractor)
    if cache_dir is None:
        return parse_file(ef)
    try:
        sha = hashlib.sha256(ef.abs_path.read_bytes()).hexdigest()
    except OSError:
        return parse_file(ef)
    path = _cache_path(cache_dir, ef, sha)
    if path.is_file():
        try:
            with path.open("rb") as fh:
                cached = pickle.load(fh)
            if isinstance(cached, FileResult) and cached.content_sha256 == sha:
                return cached
        except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ImportError):
            pass
    result = parse_file(ef)
    if result.status is FileStatus.PARSED:  # failures are recomputed, never cached
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(result, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    return result


# --------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AttributionLink:
    observation: Observation
    users: tuple[str, ...]  # registered users its attribution identifiers belong to


@dataclass(frozen=True)
class ResourceConflict:
    resource_id: str
    users: tuple[str, ...]  # registered users among the conflicting person-groups
    groups: tuple[tuple[str, ...], ...]  # identifiers ("kind:value") of each distinct person-group
    links: tuple[AttributionLink, ...]


@dataclass(frozen=True)
class ResourceCategory:
    resource_id: str
    category: str  # a deletion_rules category, DATA_FLOW, UNDETERMINED or CONFLICTED
    basis: str
    candidates: tuple[tuple[str, str], ...]  # (category, basis) of every observation


CONFLICTED = "CONFLICTED"


@dataclass(frozen=True)
class EvidenceIndex:
    files: tuple[FileResult, ...]
    observations: tuple[Observation, ...]
    by_resource: Mapping[str, tuple[Observation, ...]]
    by_identifier: Mapping[IdNode, tuple[Observation, ...]]
    coverage: tuple[CoverageScope, ...]
    lineage: tuple[LineageEdge, ...]
    lineage_by_resource: Mapping[str, tuple[LineageEdge, ...]]
    aliases: tuple[AliasLink, ...]
    unresourced: tuple[UnresourcedMention, ...]  # mentions no alias could resolve
    conflicts: Mapping[str, ResourceConflict]
    categories: Mapping[str, ResourceCategory]
    activity_unparsed: tuple[str, ...]
    graph: IdentityGraph | None = None

    # ---------------------------------------------------------------- queries

    def file(self, file_id: str) -> FileResult:
        for f in self.files:
            if f.file_id == file_id:
                return f
        raise KeyError(file_id)

    def is_conflicted(self, resource_id: str) -> bool:
        return resource_id in self.conflicts

    def conflict_at(self, resource_id: str, audit_at) -> ResourceConflict | None:
        """The attribution conflict as visible at audit_at (links recorded later are ignored)."""
        conflict = self.conflicts.get(resource_id)
        if conflict is None:
            return None
        usable = [link.observation for link in conflict.links if is_record_usable(link.observation.record_time, audit_at)]
        return _conflicts({resource_id: usable}, self.graph).get(resource_id)

    def category_at(self, resource_id: str, audit_at) -> ResourceCategory:
        """The category decided only by observations whose record time <= audit_at."""
        obs = [o for o in self.by_resource.get(resource_id, ()) if is_record_usable(o.record_time, audit_at)]
        if not obs:
            return ResourceCategory(resource_id, UNDETERMINED, "no observation at audit_at", ())
        return _category(resource_id, obs)

    def category(self, resource_id: str) -> ResourceCategory:
        return self.categories.get(resource_id) or ResourceCategory(resource_id, UNDETERMINED, "no observation", ())

    def absence_proofs(self, resource_id: str) -> tuple[CoverageScope, ...]:
        """Scopes whose omission of ``resource_id`` proves it ABSENT in that copy."""
        system = namespace_system(resource_id)
        return tuple(s for s in self.coverage if s.system_id == system and s.proves_absent(resource_id))

    def attributing_observations(self, identity: IdentitySet) -> Mapping[str, tuple[Observation, ...]]:
        """D0: resources linked to the subject by an attribution key in a usable record.

        A record is usable when its own time <= audit_at (split gate, plan
        10.4). Citation eligibility is not checked here.
        """
        keys = identity.attribution_keys()
        out: dict[str, set[Observation]] = defaultdict(set)
        for node in keys:
            for obs in self.by_identifier.get(node, ()):
                if is_record_usable(obs.record_time, identity.audit_at):
                    out[obs.resource_id].add(obs)
        return MappingProxyType({rid: tuple(sorted(v, key=_obs_key)) for rid, v in sorted(out.items())})

    def kept_resources(self, identity: IdentitySet) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """(kept, conflicted) resource IDs for the subject under rule R-A with D0."""
        attributed = self.attributing_observations(identity)
        kept = tuple(r for r in attributed if r not in self.conflicts)
        conflicted = tuple(r for r in attributed if r in self.conflicts)
        return kept, conflicted

    # ---------------------------------------------------------------- reports

    def reconciliation(self) -> list[dict]:
        rows = []
        for f in self.files:
            rows.append({
                "file_id": f.file_id, "file_path": f.file_path, "parser": f.parser,
                "kind": f.source_kind, "status": f.status.value, "units": f.units,
                "observations": len(f.observations), "coverage": len(f.coverage), "lineage": len(f.lineage),
                "undecided": len(f.undecided_categories), "unresourced": len(f.unresourced), "reason": f.reason,
            })
        return rows


def default_cache_dir(repo_root: Path) -> Path:
    return cache_root(repo_root) / "evidence"


def format_reconciliation(index: EvidenceIndex) -> str:
    """Per-file ledger plus totals; every manifest row appears exactly once."""
    rows = index.reconciliation()
    header = f"{'file_id':<12} {'kind':<20} {'status':<16} {'units':>6} {'obs':>5} {'cov':>4} {'lin':>4}  reason"
    lines = ["Evidence reconciliation", header, "-" * len(header)]
    for r in rows:
        lines.append(f"{r['file_id']:<12} {r['kind'] or r['parser']:<20} {r['status']:<16} {r['units']:>6} "
                     f"{r['observations']:>5} {r['coverage']:>4} {r['lineage']:>4}  {r['reason']}")
    by_status: dict[str, int] = defaultdict(int)
    for r in rows:
        by_status[r["status"]] += 1
    log_lines = [s for f in index.files if f.parser == "log" for _, s in f.line_status]
    parsed_lines = sum(1 for s in log_lines if s == "PARSED")
    lines += [
        "",
        f"files: {len(rows)} = " + " + ".join(f"{n} {k}" for k, n in sorted(by_status.items())),
        f"file observations: {sum(r['observations'] for r in rows)}; index observations "
        f"(incl. activity links and alias-resolved documents): {len(index.observations)}",
        f"log lines: {len(log_lines)} = {parsed_lines} PARSED + {len(log_lines) - parsed_lines} IGNORED",
        f"resources: {len(index.by_resource)}; identifiers: {len(index.by_identifier)}; "
        f"lineage edges: {len(index.lineage)}; coverage scopes: {len(index.coverage)}",
        f"conflicted resources: {len(index.conflicts)}; unresolved document mentions: {len(index.unresourced)}",
    ]
    return "\n".join(lines)


def _obs_key(o: Observation):
    return (o.source_id, o.locator, o.resource_id, o.record_time.isoformat(), o.state_hint or "")


def build_index(evidence_files: Sequence[EvidenceFile], activity: Iterable[ActivityEvent],
                identity_graph: IdentityGraph | None = None, cache_dir: Path | None = None,
                image_extractor: ImageExtractorFn | None = None) -> EvidenceIndex:
    files = tuple(parse_file_cached(ef, cache_dir, image_extractor)
                  for ef in sorted(evidence_files, key=lambda e: e.file_id))
    act_lineage, act_obs, aliases, act_unparsed = activity_facts(activity)

    observations: list[Observation] = [o for f in files for o in f.observations]
    observations.extend(act_obs)

    # Resolve document mentions that name no resource through catalog aliases.
    alias_map: dict[str, list[AliasLink]] = defaultdict(list)
    for link in aliases:
        alias_map[link.alias].append(link)
    unresolved: list[UnresourcedMention] = []
    for f in files:
        for mention in f.unresourced:
            links = [link for ref in mention.references for link in alias_map.get(ref, ())]
            if not links:
                unresolved.append(mention)
                continue
            for link in links:
                category, basis = category_for_namespace(link.resource_id)
                pii = frozenset({IdType.EMAIL: "email", IdType.PHONE: "phone", IdType.EMAIL_HASH: "email_hash"}[h.kind]
                                for h in mention.identifiers if h.kind is not IdType.USER_ID)
                observations.append(Observation(
                    source_id=mention.source_id, source_kind=SourceKind(f.source_kind),
                    system_id=namespace_system(link.resource_id), copy="document",
                    collection="document", resource_id=link.resource_id, data_category=category,
                    category_basis=f"{basis}; resource via alias {link.alias} ({link.source_id})",
                    identifiers_found=mention.identifiers, pii_fields_present=pii,
                    state_hint=StateHint.PRESENT, state_fields=(),
                    record_time=max(mention.record_time, link.record_time),
                    manifest_time=_manifest_time(evidence_files, mention.source_id),
                    locator=f"{mention.locator} via alias {link.alias} ({link.source_id})",
                ))

    observations.sort(key=_obs_key)
    by_resource: dict[str, list[Observation]] = defaultdict(list)
    by_identifier: dict[IdNode, list[Observation]] = defaultdict(list)
    for obs in observations:
        by_resource[obs.resource_id].append(obs)
        for hit in obs.identifiers_found:
            node = IdNode(hit.kind, hit.value)
            if not by_identifier[node] or by_identifier[node][-1] is not obs:
                by_identifier[node].append(obs)

    lineage = tuple(sorted((e for f in files for e in f.lineage), key=_edge_key)) + tuple(
        sorted(act_lineage, key=_edge_key))
    lineage_by_resource: dict[str, list[LineageEdge]] = defaultdict(list)
    for edge in lineage:
        lineage_by_resource[edge.upstream].append(edge)
        if edge.downstream != edge.upstream:
            lineage_by_resource[edge.downstream].append(edge)

    return EvidenceIndex(
        files=files,
        observations=tuple(observations),
        by_resource=MappingProxyType({k: tuple(v) for k, v in sorted(by_resource.items())}),
        by_identifier=MappingProxyType({k: tuple(v) for k, v in sorted(by_identifier.items())}),
        coverage=tuple(s for f in files for s in f.coverage),
        lineage=lineage,
        lineage_by_resource=MappingProxyType({k: tuple(v) for k, v in sorted(lineage_by_resource.items())}),
        aliases=tuple(aliases),
        unresourced=tuple(unresolved),
        conflicts=MappingProxyType(_conflicts(by_resource, identity_graph)),
        categories=MappingProxyType({rid: _category(rid, obs) for rid, obs in sorted(by_resource.items())}),
        activity_unparsed=act_unparsed,
        graph=identity_graph,
    )


def _manifest_time(evidence_files: Sequence[EvidenceFile], file_id: str):
    for ef in evidence_files:
        if ef.file_id == file_id:
            return ef.captured_at
    raise KeyError(file_id)


def _edge_key(e: LineageEdge):
    return (e.source_id, e.upstream, e.downstream, e.kind, e.record_time.isoformat())


def _users_of(obs: Observation, graph: IdentityGraph | None) -> tuple[str, ...]:
    users: set[str] = set()
    for hit in obs.identifiers_found:
        if hit.kind not in ATTRIBUTION_KEY_TYPES:
            continue
        node = IdNode(hit.kind, hit.value)
        if graph is None:
            if hit.kind is IdType.USER_ID:
                users.add(hit.value)
            continue
        users.update(e.user_id for e in graph.by_node.get(node, ()))
    return tuple(sorted(users))


def _conflicts(by_resource: Mapping[str, list[Observation]], graph: IdentityGraph | None) -> dict:
    """Resources whose attribution identifiers describe more than one person.

    Identifiers are grouped per resource: identifiers seen in the same
    observation, or belonging to the same registered user, are one person.
    A resource is CONFLICTED when more than one group remains and at least one
    group is a registered user. That catches a catalog link to one user next
    to a record showing someone else's (possibly unregistered) email, while
    an unregistered person seen with the same identifiers everywhere is not a
    conflict.
    """
    out: dict[str, ResourceConflict] = {}
    for rid in sorted(by_resource):
        obs = [o for o in by_resource[rid] if any(h.kind in ATTRIBUTION_KEY_TYPES for h in o.identifiers_found)]
        if len(obs) < 2:
            continue
        parent: dict[str, str] = {}

        def find(x: str) -> str:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            parent[find(a)] = find(b)

        for o in obs:
            nodes = [f"{h.kind.value}:{h.value}" for h in o.identifiers_found if h.kind in ATTRIBUTION_KEY_TYPES]
            for n in nodes:
                find(n)
                for user in _users_of_node(n, graph):
                    union(n, f"registered:{user}")
            for a, b in zip(nodes, nodes[1:]):
                union(a, b)
        groups: dict[str, set[str]] = defaultdict(set)
        for node in list(parent):
            groups[find(node)].add(node)
        members = [sorted(g) for g in groups.values()]
        registered = sorted({n.split(":", 1)[1] for g in members for n in g if n.startswith("registered:")})
        if len(members) > 1 and registered:
            links = tuple(AttributionLink(o, _users_of(o, graph)) for o in obs)
            out[rid] = ResourceConflict(
                rid, tuple(registered),
                tuple(sorted(tuple(n for n in g if not n.startswith("registered:")) for g in members)), links)
    return out


def _users_of_node(node: str, graph: IdentityGraph | None) -> tuple[str, ...]:
    kind, value = node.split(":", 1)
    if kind == IdType.USER_ID.value and (graph is None or graph.by_node.get(IdNode(IdType.USER_ID, value))):
        return (value,)
    if graph is None:
        return ()
    return tuple(sorted({e.user_id for e in graph.by_node.get(IdNode(IdType(kind), value), ())}))


def _category(rid: str, observations: Sequence[Observation]) -> ResourceCategory:
    candidates = tuple(sorted({(o.data_category, o.category_basis) for o in observations}))
    strong = sorted({c for c, b in candidates if c != UNDETERMINED and not is_weak_basis(b)})
    weak = sorted({c for c, b in candidates if c != UNDETERMINED and is_weak_basis(b)})
    if len(strong) == 1:
        overridden = " (overrides weak evidence)" if weak and weak != strong else ""
        return ResourceCategory(rid, strong[0], "explicit" + overridden, candidates)
    if len(strong) > 1:
        return ResourceCategory(rid, CONFLICTED, "explicit observations disagree", candidates)
    if len(weak) == 1:
        return ResourceCategory(rid, weak[0], "weak evidence only", candidates)
    if len(weak) > 1:
        return ResourceCategory(rid, UNDETERMINED, "weak observations disagree", candidates)
    return ResourceCategory(rid, UNDETERMINED, "no observation decides the category", candidates)
