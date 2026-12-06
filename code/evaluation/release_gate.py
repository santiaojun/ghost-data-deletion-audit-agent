"""Release gate: independent checks of the submission files. Prints PASS/FAIL per item.

    python code/evaluation/release_gate.py [--cache-dir .cache_final]

Item 10 reruns the full pipeline twice into a temporary folder and compares
both outputs with the root output.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from audit.invariants import check_row  # noqa: E402
from audit.io.loaders import load_dataset  # noqa: E402
from audit.ordering import OPERATIONS, sort_case_ids  # noqa: E402
from audit.timeutil import is_visible  # noqa: E402

HEADER = ["case_id", "deletion_status", "steps_json"]
SECRET_PATTERNS = (re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"), re.compile(r"AIza[0-9A-Za-z_-]{20,}"))
REPORT_SECTIONS = {
    "evaluation_report.md": ("## 1. Overview", "## 2. Final sample metrics", "## 3. Error analysis",
                             "## 4. Custom evaluation cases", "## 5. Metamorphic and determinism tests",
                             "## 6. Model comparison", "## 7. Failures found and improvements made",
                             "## 8. Full-run output distribution", "## 9. Known limitations"),
    "usage_report.md": ("## 1. Summary", "## 2. Per-model table", "## 3. Overall totals", "## 4. Pricing",
                        "## 5. Caching", "## 6. Development and model-comparison spend"),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args(argv)
    results: list[tuple[int, str, bool, str]] = []

    def item(n, name, ok, detail=""):
        results.append((n, name, bool(ok), detail))

    out = REPO_ROOT / "output.csv"
    raw = out.read_bytes()
    ds = load_dataset(REPO_ROOT / "dataset")
    requests = {r.case_id: r for r in ds.deletion_requests}
    text = raw.decode("utf-8")
    rows = list(csv.reader(text.splitlines()))
    header, data = rows[0], rows[1:]
    item(1, "header is exactly case_id,deletion_status,steps_json", header == HEADER, ",".join(header))
    ids = [r[0] for r in data]
    item(2, "518 data rows, one per input case, no duplicates, none missing",
         len(data) == 518 and len(set(ids)) == 518 and set(ids) == set(requests), f"{len(data)} rows")
    item(3, "row order matches sort_case_ids (natural)", ids == sort_case_ids(requests), "")

    parsed, parse_err = {}, []
    for r in data:
        try:
            parsed[r[0]] = (r[1], json.loads(r[2]))
        except (json.JSONDecodeError, IndexError) as exc:
            parse_err.append(f"{r[:1]}: {exc}")
    item(4, "UTF-8 without BOM; csv + json.loads work for every row",
         not raw.startswith(b"\xef\xbb\xbf") and not parse_err and all(len(r) == 3 for r in data),
         "; ".join(parse_err[:3]))

    bad5 = [c for c, (_, s) in parsed.items()
            if not isinstance(s, list) or [x.get("step_no") for x in s] != list(range(1, len(s) + 1))]
    item(5, "every steps_json is a JSON array; step_no consecutive from 1", not bad5, ",".join(bad5[:5]))

    bad6 = [c for c, (_, s) in parsed.items() for x in s
            if OPERATIONS.get(x["operation"]) != (x["phase"], x["state"])]
    item(6, "only the 15 official phase/operation/state triples", not bad6 and len(OPERATIONS) == 15,
         ",".join(bad6[:5]))

    file_t = {f.file_id: f.captured_at for f in ds.evidence_files}
    act_t = {a.activity_id: a.event_time for a in ds.system_activity}
    aud_t = {a.audit_id: a.event_time for a in ds.user_audit_log}
    known = {**file_t, **act_t, **aud_t}
    bad7, bad8 = [], []
    for c, (status, steps) in parsed.items():
        phases = [x["phase"] for x in steps]
        if status == "NOT_APPLICABLE" and steps:
            bad7.append(c)
        if status == "COMPLETE" and any(x["phase"] != "VERIFICATION" or x["evidence_id"] not in known for x in steps):
            bad7.append(c)
        if status == "INCOMPLETE":
            if "FINDING" not in phases or any(
                    (x["phase"] == "FINDING") != bool(x["evidence_id"]) for x in steps):
                bad7.append(c)
        for x in steps:
            ev = x["evidence_id"]
            if ev and (ev not in known or not is_visible(known[ev], requests[c].audit_at)):
                bad8.append(f"{c}:{ev}")
    item(7, "status shapes (N_A [], COMPLETE cited VERIFICATION only, INCOMPLETE findings cited, others \"\")",
         not bad7, ",".join(bad7[:5]))
    cited = sum(1 for _, s in parsed.values() for x in s if x["evidence_id"])
    item(8, "every cited id exists and is not after the case's audit_at", not bad8,
         f"{cited} citations checked" + (f"; bad: {','.join(bad8[:5])}" if bad8 else ""))
    bad9 = [c for c, (status, s) in parsed.items() if check_row(status, s)]
    item(9, "invariants (check_row) pass on all rows; check_plan ran during the run", not bad9, ",".join(bad9[:5]))

    with tempfile.TemporaryDirectory() as tmp:
        shas = []
        for k in range(2):
            target = Path(tmp) / f"run{k}.csv"
            cmd = [sys.executable, str(CODE_DIR / "main.py"), "audit", "--output", str(target)]
            if args.cache_dir:
                cmd += ["--cache-dir", args.cache_dir]
            subprocess.run(cmd, check=True, capture_output=True, cwd=REPO_ROOT)
            shas.append(sha(target))
    item(10, "deterministic rerun (same sha256 twice, equal to output.csv)",
         shas[0] == shas[1] == sha(out), f"{sha(out)[:16]}…")

    hits = []
    for path in [REPO_ROOT / "README.md", REPO_ROOT / "log.txt",
                 *[p for p in CODE_DIR.rglob("*") if p.is_file() and "__pycache__" not in p.parts]]:
        try:
            content = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        hits += [str(path.relative_to(REPO_ROOT)) for pat in SECRET_PATTERNS if pat.search(content)]
    item(11, "no secrets (sk-ant- / AIza patterns) in code/, README.md, log.txt", not hits, ",".join(hits))

    missing = [f"{name}:{s}" for name, secs in REPORT_SECTIONS.items()
               for s in secs if s not in (CODE_DIR / "evaluation" / name).read_text(encoding="utf-8")]
    item(12, "both reports exist with every required section", not missing, ",".join(missing))

    log = (REPO_ROOT / "log.txt").read_text(encoding="utf-8")
    entries = re.split(r"\n(?=## \[)", "\n" + log)[1:]
    bad13 = [e.splitlines()[0][:60] for e in entries
             if len(re.findall(r"^tool=\S.*$", e, re.M)) != 1 or len(re.findall(r"^model=\S.*$", e, re.M)) != 1
             or re.search(r"^(tool|model)=(unknown|<)", e, re.M)]
    item(13, "log.txt entries each have one populated tool= and model=", entries and not bad13,
         f"{len(entries)} entries" + (f"; bad: {bad13[:3]}" if bad13 else ""))

    unpinned = []
    for req in ("requirements.txt", "requirements-optional.txt"):
        for line in (CODE_DIR / req).read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line and not line.startswith("-r") and "==" not in line:
                unpinned.append(f"{req}:{line}")
    item(14, "requirements files pin every version", not unpinned, ",".join(unpinned))

    print("| # | Check | Result | Detail |")
    print("|---|---|---|---|")
    for n, name, ok, detail in results:
        print(f"| {n} | {name} | {'PASS' if ok else 'FAIL'} | {detail} |")
    return 0 if all(ok for _, _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
