"""Measure the AI components and choose models (Prompt 5, Gemini comparison added).

    python code/evaluation/ai_eval.py                       # all candidates, writes ai_eval_results.json
    python code/evaluation/ai_eval.py --intent-models anthropic/claude-haiku-5-5 --image-models google/gemini-3.8-flash

Model specs are ``provider/model``. Gemini candidates are included only when
GEMINI_API_KEY is set.

Intent:
* routed set = every request the rule pass does not accept (10 eval
  non-deletion requests, 20 free-form sample requests, 14 custom cases);
  each candidate model classifies it LLM-only;
* full pipeline (rules + chosen model) over all 518 eval requests against
  the hand labels -> confusion matrix;
* optional ablation: the smallest model LLM-only over all 518.

Screenshots: each candidate transcribes the 11 screenshots; field-level
precision/recall against the spike's hand transcriptions.

Bars: intent 100% on the routed set with no flagged answers; screenshots
core precision 1.0 (no invented identifiers) and core recall >= 0.95. The
production model (code/config/models.json) is kept unless a challenger is
strictly more accurate; ties keep production.

Cost / tokens / latency per candidate come from each item's latest
successful, non-cached call in that provider's ledger (a cached replay has
no latency or tokens).

Labels and transcriptions are read only here, never by the pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from audit.evidence.image_extract import ImageExtractor  # noqa: E402
from audit.evidence.index import build_index  # noqa: E402
from audit.evidence.model import EMAIL_RE, RESOURCE_ID_RE, USER_ID_RE  # noqa: E402
from audit.identity import IdentityGraph, IdNode, IdType, normalize_value  # noqa: E402
from audit.intent import IntentClassifier, rule_pass  # noqa: E402
from audit.io.loaders import load_dataset  # noqa: E402
from audit.llm import clock  # noqa: E402
from audit.llm.env import has_key, load_env_file  # noqa: E402
from audit.llm.factory import ledger_path, make_client, task_config  # noqa: E402
from audit.llm.usage import read_entries, summarize  # noqa: E402

FIXTURES = CODE_DIR / "evaluation" / "fixtures"
RESULTS = CODE_DIR / "evaluation" / "ai_eval_results.json"
ANTHROPIC_CANDIDATES = ("anthropic/claude-haiku-5-5", "anthropic/claude-sonnet-5-5", "anthropic/claude-opus-5-5")
GOOGLE_CANDIDATES = ("google/gemini-3.5-flash-lite", "google/gemini-3.8-flash", "google/gemini-4-argon")


def default_candidates() -> list[str]:
    load_env_file(REPO_ROOT / ".env")
    return list(ANTHROPIC_CANDIDATES) + (list(GOOGLE_CANDIDATES) if has_key("GEMINI_API_KEY") else [])


def client_for(spec: str, run_id: str):
    provider, model = spec.split("/", 1)
    return make_client(REPO_ROOT, model, "low", run_id, provider=provider)


# --------------------------------------------------------------------------- intent

def intent_items(ds) -> tuple[list[dict], dict[str, bool]]:
    labels = json.loads((FIXTURES / "intent_labels.json").read_text(encoding="utf-8"))
    non_deletion = labels["non_deletion"]
    truth = {r.case_id: r.case_id not in non_deletion for r in ds.deletion_requests}
    routed = [{"id": r.case_id, "text": r.request_text, "truth": truth[r.case_id], "set": "eval"}
              for r in ds.deletion_requests if rule_pass(r.request_text) is None]
    # Every public sample is a deletion request (sample_output has no NOT_APPLICABLE row).
    routed += [{"id": r.case_id, "text": r.request_text, "truth": True, "set": "sample"}
               for r in ds.sample_deletion_requests if rule_pass(r.request_text) is None]
    custom = json.loads((FIXTURES / "intent_custom_cases.json").read_text(encoding="utf-8"))["cases"]
    routed += [{"id": c["id"], "text": c["text"], "truth": c["authorizes_deletion"], "set": "custom"} for c in custom]
    return routed, truth


def confusion(pairs: list[tuple[bool, bool | None]]) -> dict:
    """pairs of (truth, predicted); predicted None = flagged."""
    m = {"deletion->deletion": 0, "deletion->not_applicable": 0, "not_applicable->deletion": 0,
         "not_applicable->not_applicable": 0, "flagged": 0}
    for truth, pred in pairs:
        if pred is None:
            m["flagged"] += 1
            continue
        m[f"{'deletion' if truth else 'not_applicable'}->{'deletion' if pred else 'not_applicable'}"] += 1
    m["accuracy"] = round((m["deletion->deletion"] + m["not_applicable->not_applicable"]) / max(1, len(pairs)), 4)
    return m


def run_intent(spec: str, items: list[dict], use_rules: bool, workers: int, run_id: str) -> list[dict]:
    clf = IntentClassifier(client_for(spec, run_id))

    def one(item):
        d = clf.classify(item["id"], item["text"], use_rules=use_rules)
        return {**item, "pred": d.authorizes_deletion, "type": d.request_type, "method": d.method,
                "rationale": d.rationale}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, items))


# --------------------------------------------------------------------------- screenshots

def _core_facts(records: list[dict]) -> set[tuple]:
    facts = set()
    for rec in records:
        rid = rec["resource_id"].strip().lower()
        rid = rid if RESOURCE_ID_RE.fullmatch(rid or "-") else ""
        if rid:
            facts.add(("resource", rid))
        for u in rec["user_ids"]:
            if USER_ID_RE.match(u.strip()):
                facts.add((rid, "user_id", u.strip()))
        for e in rec["emails"]:
            if EMAIL_RE.match(e.strip()):
                facts.add((rid, "email", normalize_value(IdType.EMAIL, e)))
        for p in rec["phones"]:
            digits = normalize_value(IdType.PHONE, p)
            if len(digits) >= 7:
                facts.add((rid, "phone", digits))
    return facts


def _prf(pred: set, truth: set) -> dict:
    tp = len(pred & truth)
    return {"tp": tp, "fp": len(pred - truth), "fn": len(truth - pred),
            "precision": round(tp / len(pred), 4) if pred else 1.0,
            "recall": round(tp / len(truth), 4) if truth else 1.0}


def score_screenshots(outputs: dict[str, dict | None]) -> dict:
    truth = json.loads((FIXTURES / "screenshot_truth.json").read_text(encoding="utf-8"))["screenshots"]
    per, all_core_p, all_core_t, all_ref_p, all_ref_t = {}, set(), set(), set(), set()
    for name, t in sorted(truth.items()):
        out = outputs.get(name)
        t_core = _core_facts([{**r, "phones": r["phones"]} for r in t["records"]])
        t_ref = set(t["references"])
        if out is None:
            per[name] = {"failed": True, "core": _prf(set(), t_core)}
            all_core_t |= {(name,) + f for f in t_core}
            continue
        p_core = _core_facts(out["records"])
        p_ref = {r.strip() for rec in out["records"] for r in rec["references"] if r.strip()}
        per[name] = {"core": _prf(p_core, t_core), "references": _prf(p_ref, t_ref),
                     "core_false_positives": sorted(map(list, p_core - t_core)),
                     "core_misses": sorted(map(list, t_core - p_core))}
        all_core_p |= {(name,) + f for f in p_core}
        all_core_t |= {(name,) + f for f in t_core}
        all_ref_p |= {(name, r) for r in p_ref}
        all_ref_t |= {(name, r) for r in t_ref}
    by_field = {}
    for field in ("resource", "user_id", "email", "phone"):
        sel = (lambda f: f[1] == "resource") if field == "resource" else (lambda f, fl=field: f[2] == fl)
        by_field[field] = _prf({f for f in all_core_p if sel(f)}, {f for f in all_core_t if sel(f)})
    return {"per_screenshot": per, "core": _prf(all_core_p, all_core_t), "by_field": by_field,
            "references": _prf(all_ref_p, all_ref_t)}


def run_images(spec: str, ds, workers: int, run_id: str) -> tuple[dict, dict]:
    extractor = ImageExtractor(client_for(spec, run_id))
    images = [ef for ef in ds.evidence_files if ef.abs_path.suffix.lower() == ".png"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        raw = list(pool.map(lambda ef: extractor.extract(ef, ef.abs_path.read_bytes()), images))
    outputs = {ef.abs_path.name: (None if "__error__" in r else r) for ef, r in zip(images, raw)}
    by_file_id = {ef.file_id: (None if "__error__" in r else r) for ef, r in zip(images, raw)}
    return outputs, by_file_id


# --------------------------------------------------------------------------- main

def cost_stats(spec: str, purpose: str, item_ids: set[str]) -> dict:
    """Tokens, latency and cost of the latest successful real call per item."""
    provider, model = spec.split("/", 1)
    latest = {}
    for e in read_entries(ledger_path(REPO_ROOT, provider)):
        if e.model == model and e.purpose == purpose and e.item_id in item_ids and e.ok and not e.cache_hit:
            latest[e.item_id] = e  # entries are in time order: the last one wins
    calls = list(latest.values())
    n = len(calls)
    cost = sum(e.cost_usd for e in calls if e.cost_usd is not None)
    return {"items_with_calls": n, "input_tokens": sum(e.input_tokens for e in calls),
            "output_tokens": sum(e.output_tokens for e in calls),
            "mean_latency_ms": round(sum(e.latency_ms for e in calls) / n) if n else None,
            "cost_usd": round(cost, 6), "cost_per_item_usd": round(cost / n, 6) if n else None,
            "unpriced": sum(1 for e in calls if e.cost_usd is None)}


def _image_key(score: dict) -> tuple:
    core = score["core"]
    return (core["precision"], core["recall"], score["references"]["precision"], score["references"]["recall"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--intent-models", nargs="*", default=None)
    ap.add_argument("--image-models", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ablation", action="store_true", help="production intent model LLM-only over all 518")
    args = ap.parse_args(argv)
    intent_models = args.intent_models or default_candidates()
    image_models = args.image_models or default_candidates()
    run_id = f"ai-eval-{int(clock.wall_time())}"
    ds = load_dataset(REPO_ROOT / "dataset")
    results: dict = {"run_id": run_id, "intent": {}, "images": {}}
    prod_intent = "{provider}/{model}".format(**task_config("intent"))
    prod_image = "{provider}/{model}".format(**task_config("image_extract"))

    routed, truth = intent_items(ds)
    routed_ids = {i["id"] for i in routed}
    results["intent"]["routed_set"] = {"size": len(routed), "by_set": {
        s: sum(1 for i in routed if i["set"] == s) for s in ("eval", "sample", "custom")}}
    for spec in intent_models:
        rows = run_intent(spec, routed, use_rules=False, workers=args.workers, run_id=run_id)
        cm = confusion([(r["truth"], r["pred"]) for r in rows])
        errors = [{k: r[k] for k in ("id", "set", "truth", "pred", "type", "rationale")}
                  for r in rows if r["pred"] != r["truth"]]
        entry = {"routed": cm, "errors": errors, "passes_bar": cm["accuracy"] == 1.0 and cm["flagged"] == 0,
                 "usage": cost_stats(spec, "intent", routed_ids)}
        results["intent"][spec] = entry
        print(f"intent {spec}: {cm} {entry['usage']}")
    results["intent"]["production"] = prod_intent
    if prod_intent in results["intent"]:
        base = results["intent"][prod_intent]["routed"]["accuracy"]
        results["intent"]["gemini_measurably_better"] = [
            s for s in intent_models if s.startswith("google/") and results["intent"][s]["routed"]["accuracy"] > base]

    eval_items = [{"id": r.case_id, "text": r.request_text, "truth": truth[r.case_id], "set": "eval"}
                  for r in ds.deletion_requests]
    rows = run_intent(prod_intent, eval_items, use_rules=True, workers=args.workers, run_id=run_id)
    results["intent"]["pipeline_518"] = {
        "model": prod_intent, "confusion": confusion([(r["truth"], r["pred"]) for r in rows]),
        "by_method": {m: sum(1 for r in rows if r["method"] == m) for m in ("rule", "llm", "flagged")},
        "llm_decisions": [{k: r[k] for k in ("id", "pred", "type", "rationale")}
                          for r in rows if r["method"] != "rule"]}
    print("pipeline 518:", results["intent"]["pipeline_518"]["confusion"])
    if args.ablation:
        rows = run_intent(prod_intent, eval_items, use_rules=False, workers=args.workers, run_id=run_id)
        results["intent"]["llm_only_518"] = {"model": prod_intent,
                                             "confusion": confusion([(r["truth"], r["pred"]) for r in rows])}
        print("llm-only 518:", results["intent"]["llm_only_518"]["confusion"])

    image_ids = {ef.file_id for ef in ds.evidence_files if ef.abs_path.suffix.lower() == ".png"}
    for spec in image_models:
        outputs, _ = run_images(spec, ds, args.workers, run_id)
        score = score_screenshots(outputs)
        core = score["core"]
        score["passes_bar"] = core["precision"] == 1.0 and core["recall"] >= 0.95
        score["usage"] = cost_stats(spec, "image_extract", image_ids)
        results["images"][spec] = score
        print(f"images {spec}: core P={core['precision']} R={core['recall']} refs={score['references']} "
              f"{score['usage']}")
    results["images"]["production"] = prod_image
    if prod_image in results["images"]:
        base = _image_key(results["images"][prod_image])
        results["images"]["gemini_measurably_better"] = [
            s for s in image_models if s.startswith("google/") and _image_key(results["images"][s]) > base]

    graph = IdentityGraph.build(ds.user_identities, ds.user_audit_log)
    extractor = ImageExtractor(client_for(prod_image, run_id))
    idx = build_index(ds.evidence_files, ds.system_activity, graph, image_extractor=extractor)
    conflict = idx.conflicts.get("marketing_001")
    results["marketing_001"] = None if conflict is None else {
        "users": list(conflict.users), "groups": [list(g) for g in conflict.groups],
        "links": [link.observation.source_id for link in conflict.links]}
    results["index_after_images"] = {
        "files": {s: sum(1 for f in idx.files if f.status.value == s) for s in
                  ("PARSED", "DEFERRED_TO_VLM", "FAILED")},
        "conflicts": sorted(idx.conflicts),
        "image_observations": sum(1 for o in idx.observations if o.source_kind.value == "image"),
        "unresolved_mentions": [(m.source_id, list(m.references)) for m in idx.unresourced],
        "rejected_values": sum(f.rejected_values for f in idx.files),
        "image_identifier_registration": _registration(idx, graph),
    }
    print("marketing_001:", results["marketing_001"])

    results["usage_this_run"] = {
        p: summarize([e for e in read_entries(ledger_path(REPO_ROOT, p)) if e.run_id == run_id])["total"]
        for p in ("anthropic", "google")}
    RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    print("usage this run:", results["usage_this_run"])
    return 0


def _registration(idx, graph) -> dict:
    """How many screenshot identifiers match the identity tables (ownership is decided by code)."""
    known = unknown = 0
    for o in idx.observations:
        if o.source_kind.value != "image":
            continue
        for h in o.identifiers_found:
            if h.kind is IdType.PHONE:
                continue
            if graph.by_node.get(IdNode(h.kind, h.value)):
                known += 1
            else:
                unknown += 1
    return {"registered": known, "unregistered": unknown}


if __name__ == "__main__":
    sys.exit(main())
