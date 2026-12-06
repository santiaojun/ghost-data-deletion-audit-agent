"""Sample evaluation: run the auditor on the 32 public samples and compare with sample_output.csv.

    python code/evaluation/main.py            # metrics + per-case error attribution
    python code/evaluation/main.py --cases case_01,case_05

Sample answers are read here only, to score predictions; nothing in
``code/audit`` reads them.

Metrics: status accuracy and confusion; exact-sequence matches (every step
field, step_no included); step precision / recall on the six fields other
than step_no; field agreement on gold steps aligned by (operation,
system_id, resource_id); citation accuracy on those aligned steps; false
COMPLETE and false NOT_APPLICABLE rates. Every missing or extra step is
attributed to one cause:

* ``attribution``: the gold resource is not kept (trail-only, ambiguous,
  rejected, conflicted or never linked to the subject);
* ``category``: kept, but its category is undetermined / conflicted, or the
  rule applied differs from the gold operation family;
* ``state``: kept and same family, but finding vs compliant differs;
* ``citation``: same step, different evidence_id;
* ``extra_resource``: predicted resource absent from the gold answer;
* ``order``: same steps, different step_no only.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from audit.io.loaders import load_dataset  # noqa: E402
from audit.pipeline import Auditor, CaseResult  # noqa: E402

FIELDS = ("step_no", "phase", "system_id", "resource_id", "operation", "state", "evidence_id")
FAMILY = {
    "REPORT_REMAINING_RECORD": "DELETE", "DELETE_RECORD": "DELETE", "VERIFY_RECORD_ABSENT": "DELETE",
    "REPORT_EXPOSED_PII": "TREAT", "REDACT_RECORD": "REDACT", "VERIFY_RECORD_REDACTED": "REDACT",
    "ANONYMIZE_RECORD": "ANONYMIZE", "VERIFY_RECORD_ANONYMIZED": "ANONYMIZE",
    "VERIFY_RECORD_PRESENT": "RETAIN", "REPORT_ACTIVE_DATA_FLOW": "FLOW", "DISABLE_DATA_FLOW": "FLOW",
    "VERIFY_DATA_FLOW_DISABLED": "FLOW", "REPORT_RESTORE_RISK": "RESTORE", "BLOCK_RESTORE": "RESTORE",
    "VERIFY_RESTORE_BLOCKED": "RESTORE",
}


def _six(s: dict) -> tuple:
    return tuple(s[f] for f in FIELDS[1:])


def _families(steps) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for s in steps:
        out.setdefault(s["resource_id"], set()).add(FAMILY[s["operation"]])
    return out


def attribute_errors(result: CaseResult, gold_steps: list[dict]) -> list[tuple[str, str]]:
    """(cause, description) for every missing or extra step of one case."""
    pred = list(result.steps)
    if [tuple(s[f] for f in FIELDS) for s in pred] == [tuple(s[f] for f in FIELDS) for s in gold_steps]:
        return []
    diag = result.diagnostics
    kept = {k["resource_id"] for k in diag.get("kept", [])}
    excluded = {e["resource_id"]: e["status"] for e in diag.get("excluded", [])}
    assessed = {a["resource_id"]: a for a in diag.get("assessments", [])}
    gold_res, pred_res = _families(gold_steps), _families(pred)
    by_key_pred = {(s["operation"], s["system_id"], s["resource_id"]): s for s in pred}
    by_key_gold = {(s["operation"], s["system_id"], s["resource_id"]): s for s in gold_steps}
    out: list[tuple[str, str]] = []
    for key, g in by_key_gold.items():
        rid = g["resource_id"]
        p = by_key_pred.get(key)
        if p is not None:
            if p["evidence_id"] != g["evidence_id"]:
                out.append(("citation", f"{key[0]} {rid}: {p['evidence_id']!r} vs gold {g['evidence_id']!r}"))
            continue
        if rid not in kept:
            out.append(("attribution", f"{key[0]} {rid}: not kept ({excluded.get(rid, 'unattributed')})"))
        elif assessed.get(rid, {}).get("excluded") or gold_res[rid] - pred_res.get(rid, set()) - {"TREAT"}:
            a = assessed.get(rid, {})
            out.append(("category", f"{key[0]} {rid}: predicted {a.get('category')} / {a.get('action')}"
                                    f" ({a.get('excluded') or a.get('category_basis')})"))
        else:
            out.append(("state", f"{key[0]} {rid}: state {assessed.get(rid, {}).get('state')}"))
    for key, p in by_key_pred.items():
        if key in by_key_gold:
            continue
        rid = p["resource_id"]
        if rid not in gold_res:
            out.append(("extra_resource", f"{key[0]} {rid} ({p['evidence_id'] or 'future'})"))
        elif not any(c in ("category", "state") and rid in d for c, d in out):
            out.append(("state", f"extra {key[0]} {rid}"))
    if not out:
        out.append(("order", "same steps, different step_no"))
    return out


def evaluate(results: list[CaseResult], gold: dict[str, tuple[str, list[dict]]]) -> dict:
    status_ok, exact = 0, 0
    confusion: Counter = Counter()
    tp = fp = fn = 0
    field_hits, field_total = 0, 0
    cite_hits, cite_total = 0, 0
    per_field: Counter = Counter()
    causes: Counter = Counter()
    per_case = []
    for r in results:
        g_status, g_steps = gold[r.case_id]
        status_ok += r.status == g_status
        confusion[(g_status, r.status)] += 1
        is_exact = r.status == g_status and [tuple(s[f] for f in FIELDS) for s in r.steps] == [
            tuple(s[f] for f in FIELDS) for s in g_steps]
        exact += is_exact
        p6, g6 = Counter(_six(s) for s in r.steps), Counter(_six(s) for s in g_steps)
        tp += sum((p6 & g6).values())
        fp += sum((p6 - g6).values())
        fn += sum((g6 - p6).values())
        pred_by_key = {(s["operation"], s["system_id"], s["resource_id"]): s for s in r.steps}
        for g in g_steps:
            p = pred_by_key.get((g["operation"], g["system_id"], g["resource_id"]))
            field_total += len(FIELDS)
            if p is not None:
                field_hits += sum(p[f] == g[f] for f in FIELDS)
                per_field.update(f for f in FIELDS if p[f] == g[f])
                cite_total += 1
                cite_hits += p["evidence_id"] == g["evidence_id"]
        errs = attribute_errors(r, g_steps)
        if r.status != g_status:
            errs = [("status", f"{r.status} vs gold {g_status}")] + errs
        causes.update(c for c, _ in errs)
        per_case.append((r.case_id, r.status, g_status, is_exact, len(r.steps), len(g_steps), errs))
    gold_not_complete = sum(n for (g, _), n in confusion.items() if g != "COMPLETE")
    gold_not_na = sum(n for (g, _), n in confusion.items() if g != "NOT_APPLICABLE")
    false_complete = sum(n for (g, p), n in confusion.items() if g != "COMPLETE" and p == "COMPLETE")
    false_na = sum(n for (g, p), n in confusion.items() if g != "NOT_APPLICABLE" and p == "NOT_APPLICABLE")
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return {
        "cases": len(results), "status_ok": status_ok, "exact": exact, "confusion": confusion,
        "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "field_hits": field_hits, "field_total": field_total, "cite_hits": cite_hits, "cite_total": cite_total, "per_field": per_field,
        "false_complete": false_complete, "gold_not_complete": gold_not_complete,
        "false_na": false_na, "gold_not_na": gold_not_na, "causes": causes, "per_case": per_case,
    }


def format_report(m: dict) -> str:
    lines = [
        f"cases: {m['cases']}",
        f"status accuracy: {m['status_ok']}/{m['cases']}",
        "confusion (gold -> predicted): " + ", ".join(f"{g}->{p} {n}" for (g, p), n in sorted(m["confusion"].items())),
        f"exact sequence: {m['exact']}/{m['cases']}",
        f"steps (6 fields, step_no excluded): TP {m['tp']} FP {m['fp']} FN {m['fn']}; "
        f"precision {m['precision']:.3f} recall {m['recall']:.3f} F1 {m['f1']:.3f}",
        f"field agreement on gold steps (aligned by operation, system, resource): {m['field_hits']}/{m['field_total']}",
        "field accuracy per field (over all gold steps): " + ", ".join(
            f"{f} {m['per_field'][f]}/{m['field_total'] // len(FIELDS)}" for f in FIELDS),
        f"citation accuracy (aligned gold steps with the same evidence_id): {m['cite_hits']}/{m['cite_total']}",
        f"false COMPLETE rate (gold not COMPLETE, predicted COMPLETE): {m['false_complete']}/{m['gold_not_complete']}",
        f"false NOT_APPLICABLE rate (gold deletion case, predicted NOT_APPLICABLE): {m['false_na']}/{m['gold_not_na']}",
        "error causes (one per missing/extra step): " + ", ".join(f"{c} {n}" for c, n in m["causes"].most_common()),
        "",
        "| case | pred | gold | exact | steps pred/gold | causes |",
        "|---|---|---|---|---|---|",
    ]
    for cid, ps, gs, ex, np_, ng, errs in m["per_case"]:
        desc = "; ".join(f"{c}: {d}" for c, d in errs) or "-"
        lines.append(f"| {cid} | {ps} | {gs} | {'yes' if ex else 'no'} | {np_}/{ng} | {desc} |")
    return "\n".join(lines)


SPLIT_SEED = 20261025
HELDOUT_SIZE = 10


def split_ids(case_ids) -> tuple[list[str], list[str]]:
    """Fixed dev / held-out split of the sample case ids (seeded, independent of results)."""
    ids = sorted(case_ids)
    heldout = set(random.Random(SPLIT_SEED).sample(ids, HELDOUT_SIZE))
    return [c for c in ids if c not in heldout], [c for c in ids if c in heldout]


def format_summary(name: str, m: dict) -> str:
    return (f"| {name} | {m['cases']} | {m['status_ok']}/{m['cases']} | {m['exact']}/{m['cases']} | "
            f"{m['precision']:.3f} / {m['recall']:.3f} / {m['f1']:.3f} | {m['field_hits']}/{m['field_total']} | "
            f"{m['cite_hits']}/{m['cite_total']} | {m['false_complete']}/{m['gold_not_complete']} |")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", default="", help="comma-separated sample case ids (default: all)")
    args = parser.parse_args(argv)
    ds = load_dataset(REPO_ROOT / "dataset")
    gold = {a.case_id: (a.deletion_status, json.loads(a.steps_json)) for a in ds.sample_output}
    wanted = set(filter(None, args.cases.split(",")))
    requests = [r for r in ds.sample_deletion_requests if not wanted or r.case_id in wanted]
    auditor = Auditor(ds, REPO_ROOT)
    results = [auditor.audit(r) for r in requests]
    print(format_report(evaluate(results, gold)))
    if not wanted:
        dev, heldout = split_ids(gold)
        print()
        print("| split | cases | status | exact sequence | step P / R / F1 | fields | citations | false COMPLETE |")
        print("|---|---|---|---|---|---|---|---|")
        for name, ids in (("dev", dev), ("held-out", heldout), ("all", dev + heldout)):
            part = [r for r in results if r.case_id in set(ids)]
            print(format_summary(name, evaluate(part, gold)))
        print()
        print(f"held-out cases (seed {SPLIT_SEED}): {', '.join(heldout)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
