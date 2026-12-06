"""End-to-end case audit: intent -> identity -> attribution -> state -> policy -> status -> plan -> invariants.

Global inputs (dataset, identity graph, evidence index, state index, rules,
trail windows) are built once by ``Auditor`` and only read afterwards. Each
case is audited from its immutable ``CaseContext``; nothing case-specific is
cached across cases, so the order in which cases run cannot change a row.

The workflow's reported status never reaches a decision; ``CaseDiagnostics``
copies it into the diagnostics ledger only.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from audit.attribution import Attribution, attribute, trail_windows
from audit.context import CaseContext, build_case_context, build_case_diagnostics
from audit.evidence.image_extract import ImageExtractor
from audit.evidence.index import EvidenceIndex, build_index, default_cache_dir
from audit.evidence.model import SourceKind
from audit.identity import IdentityGraph, IdentityResolver
from audit.intent import IntentClassifier, IntentDecision
from audit.invariants import PlanContext, check_plan, check_row
from audit.io.loaders import Dataset, DeletionRequest
from audit.llm.factory import make_task_client
from audit.planner import plan_steps
from audit.policy import RETAIN, Assessment, assess, rules_by_category, workflow_ops
from audit.state import StateIndex
from audit.status import (
    DIAG_COMPLETE_WITH_UNVERIFIED,
    MODE_DEFAULT,
    StatusDecision,
    decide_status,
    enforce_mode,
)

OUTPUT_HEADER = ("case_id", "deletion_status", "steps_json")


class InvariantError(RuntimeError):
    pass


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    status: str
    steps: tuple[dict, ...]
    decision: StatusDecision
    diagnostics: dict = field(compare=False)

    def steps_json(self) -> str:
        return serialize_steps(self.steps)


def serialize_steps(steps: Sequence[dict]) -> str:
    """Stable serialization in the sample answers' style (sorted keys, no spaces)."""
    return json.dumps(list(steps), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class Auditor:
    def __init__(self, dataset: Dataset, repo_root: Path, use_cache: bool = True,
                 intent: IntentClassifier | None = None, image_extractor=None):
        self.dataset = dataset
        self.graph = IdentityGraph.build(dataset.user_identities, dataset.user_audit_log)
        self.resolver = IdentityResolver(self.graph)
        if image_extractor is None:
            image_extractor = ImageExtractor(make_task_client(repo_root, "image_extract"))
        self.index: EvidenceIndex = build_index(
            dataset.evidence_files, dataset.system_activity, self.graph,
            default_cache_dir(repo_root) if use_cache else None, image_extractor)
        kinds = {f.file_id: SourceKind(f.source_kind) for f in self.index.files if f.source_kind}
        self.state = StateIndex.build(self.index.observations, self.index.coverage, dataset.system_activity, kinds)
        self.rules = rules_by_category(dataset.deletion_rules)
        self.workflow_ops = workflow_ops(dataset.system_activity)
        self.intent = intent if intent is not None else IntentClassifier(make_task_client(repo_root, "intent"))
        contexts = [build_case_context(r) for r in dataset.sample_deletion_requests + dataset.deletion_requests]
        self.windows = trail_windows(contexts, dataset.system_activity)
        times = {f.file_id: f.captured_at for f in dataset.evidence_files}
        times.update({a.activity_id: a.event_time for a in dataset.system_activity})
        times.update({e.audit_id: e.event_time for e in dataset.user_audit_log})
        self.citable_times = times

    # ------------------------------------------------------------------ one case

    def audit(self, request: DeletionRequest) -> CaseResult:
        ctx = build_case_context(request)
        diag: dict = {"case_id": ctx.case_id, "audit_at": ctx.audit_at.isoformat(),
                      **build_case_diagnostics(request).as_dict()}
        intent = self.intent.classify(ctx.case_id, ctx.request_text)
        diag["intent"] = {"authorizes_deletion": intent.authorizes_deletion, "type": intent.request_type,
                          "method": intent.method}
        authorized = _authorized(intent, diag)
        if not authorized:
            decision = decide_status(ctx.case_id, False, ())
            return self._finish(ctx, decision, (), (), Attribution((), ()), diag)

        identity = self.resolver.resolve(ctx)
        diag["identity"] = {"status": identity.status, "user_ids": list(identity.user_ids),
                            "historical": identity.has_historical}
        attribution = attribute(ctx, identity, self.index, self.graph, self.dataset.system_activity, self.windows)
        assessments = tuple(self._assess(k.resource_id, k.system_id, ctx) for k in attribution.kept)
        steppable = [a for a in assessments if not a.excluded]
        decision = decide_status(ctx.case_id, True, [a.status_input() for a in steppable])
        return self._finish(ctx, decision, assessments, steppable, attribution, diag)

    def _assess(self, resource_id: str, system_id: str, ctx: CaseContext) -> Assessment:
        rs = self.state.resource_state(resource_id, ctx.audit_at, system_id)
        return assess(resource_id, system_id, rs, self.index, self.rules, ctx.audit_at,
                      self.workflow_ops.get(resource_id, ()))

    def _finish(self, ctx: CaseContext, decision: StatusDecision, assessments: Sequence[Assessment],
                steppable: Sequence[Assessment], attribution: Attribution, diag: dict) -> CaseResult:
        lineage = [e for a in steppable for e in self.index.lineage_by_resource.get(a.resource_id, ())]
        plan = plan_steps(decision, steppable, lineage)
        errors = check_row(decision.status, list(plan.steps))
        if not errors:
            pctx = PlanContext(ctx.audit_at, self.citable_times, frozenset(a.resource_id for a in steppable),
                               frozenset(a.resource_id for a in steppable if a.action == RETAIN))
            errors = check_plan(decision.status, plan.steps, pctx)
        if errors:
            raise InvariantError(f"{ctx.case_id}: " + "; ".join(errors))
        diag.update({
            "status": decision.status,
            "status_diagnostics": list(decision.diagnostics),
            "unverified": [list(u) for u in decision.unverified],
            "kept": [{"resource_id": k.resource_id, "system_id": k.system_id, "method": k.method,
                      "sources": list(k.sources)} for k in attribution.kept],
            "excluded": [{"resource_id": e.resource_id, "method": e.method, "status": e.status, "detail": e.detail,
                          "candidate_cases": list(e.candidate_cases)} for e in attribution.excluded],
            "assessments": [_assessment_diag(a) for a in assessments],
            "plan_diagnostics": list(plan.diagnostics),
        })
        return CaseResult(ctx.case_id, decision.status, plan.steps, decision, diag)

    # ------------------------------------------------------------------ many cases

    def run(self, requests: Iterable[DeletionRequest], mode: str = MODE_DEFAULT) -> tuple[CaseResult, ...]:
        results = tuple(self.audit(r) for r in requests)
        enforce_mode([r.decision for r in results], mode)
        return results


def _authorized(intent: IntentDecision, diag: dict) -> bool:
    if intent.authorizes_deletion is None:
        # Never happens with the cached run; reported so it cannot pass silently.
        diag.setdefault("flags", []).append("intent_flagged_treated_as_deletion")
        return True
    return intent.authorizes_deletion


def _assessment_diag(a: Assessment) -> dict:
    return {
        "resource_id": a.resource_id, "system_id": a.system_id, "category": a.category,
        "category_basis": a.category_basis, "rule_id": a.rule_id, "action": a.action, "state": a.state,
        "findings": [[f.operation, f.proof.source_id] for f in a.findings],
        "remediations": list(a.remediations),
        "verifications": [[v.operation, v.proof.source_id if v.proof else ""] for v in a.verifications],
        "proof_level": a.proof_level, "excluded": a.excluded, "diagnostics": list(a.diagnostics),
    }


def write_output(results: Sequence[CaseResult], path: Path) -> None:
    """Exact header, one row per case in the given order, atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(OUTPUT_HEADER)
        for r in results:
            writer.writerow((r.case_id, r.status, r.steps_json()))
    os.replace(tmp, path)


def write_diagnostics(results: Sequence[CaseResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for r in results:
            fh.write(json.dumps(r.diagnostics, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def write_traces(results: Sequence[CaseResult], directory: Path) -> None:
    """One JSON trace per case: decisions, kept/excluded resources, assessments, steps."""
    directory.mkdir(parents=True, exist_ok=True)
    for r in results:
        trace = dict(r.diagnostics, steps=list(r.steps))
        tmp = directory / f"{r.case_id}.json.tmp"
        tmp.write_text(json.dumps(trace, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
        os.replace(tmp, directory / f"{r.case_id}.json")


def validate_output_file(path: Path, expected_case_ids: Sequence[str]) -> list[str]:
    """Re-read a written output CSV: exact header, one row per expected case in order, valid rows."""
    errors: list[str] = []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        rows = list(reader)
    if tuple(header or ()) != OUTPUT_HEADER:
        errors.append(f"header {header!r} != {OUTPUT_HEADER!r}")
    ids = [row[0] if row else "" for row in rows]
    if ids != list(expected_case_ids):
        errors.append(f"case ids/order differ from the input ({len(ids)} rows, {len(expected_case_ids)} expected)")
    for row in rows:
        if len(row) != 3:
            errors.append(f"{row[:1]}: {len(row)} columns")
            continue
        try:
            steps = json.loads(row[2])
        except json.JSONDecodeError as exc:
            errors.append(f"{row[0]}: invalid JSON ({exc})")
            continue
        errors.extend(f"{row[0]}: {e}" for e in check_row(row[1], steps))
    return errors


def count_unverified(results: Sequence[CaseResult]) -> int:
    return sum(1 for r in results if DIAG_COMPLETE_WITH_UNVERIFIED in r.decision.diagnostics)
