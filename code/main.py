"""Command-line entry point. Run from the repository root.

    python code/main.py                         # audit the 518 eval cases -> <repo>/output.csv (default)
    python code/main.py preflight --cases all --sort natural
    python code/main.py --strict --case case_09 --cases sample
    python code/main.py evidence                # parse evidence, print the file ledger
    python code/main.py audit --cases sample    # audit the 32 samples -> .cache/runs/output_sample.csv

Flags are parsed into a frozen RunConfig that later stages receive. Every
command starts with the preflight check of dataset/. ``audit`` writes the
output CSV (the repository-root output.csv for the eval set; sample and all
runs go to .cache/runs/ unless --output is given) and a per-case diagnostics
trace per case under .traces/ (.traces/<set>/ for non-eval runs). The first
valid full eval output is also copied to .backup/output_v1.csv. --strict fails the run when any case is
COMPLETE_WITH_UNVERIFIED. No stage reads the wall clock.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from audit.config import CASE_SET_ALL, CASE_SET_EVAL, CASE_SETS, ConfigError, RunConfig, select_cases  # noqa: E402
from audit.evidence.image_extract import ImageExtractor  # noqa: E402
from audit.evidence.index import build_index, default_cache_dir  # noqa: E402
from audit.evidence.index import format_reconciliation as format_evidence_ledger  # noqa: E402
from audit.evidence.model import FileStatus  # noqa: E402
from audit.identity import IdentityGraph  # noqa: E402
from audit.llm.factory import make_task_client  # noqa: E402
from audit.io.validators import format_reconciliation, preflight  # noqa: E402
from audit.ordering import CASE_SORT_MODES, NATURAL  # noqa: E402
from audit.pipeline import Auditor, count_unverified, validate_output_file, write_output, write_traces  # noqa: E402
from audit.paths import CACHE_ENV  # noqa: E402
from audit.status import StrictModeError, enforce_mode  # noqa: E402

COMMANDS = ("preflight", "evidence", "audit")
DEFAULT_OUTPUT = REPO_ROOT / "output.csv"
TRACE_DIR = REPO_ROOT / ".traces"
BACKUP_DIR = REPO_ROOT / ".backup"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="main.py", description="Ghost Data Still Exists deletion-audit agent")
    parser.add_argument("command", nargs="?", default="audit", choices=COMMANDS,
                        help="stage to run: audit (default), preflight or evidence")
    parser.add_argument("--strict", action="store_true",
                        help="fail the run on any COMPLETE_WITH_UNVERIFIED case (development mode)")
    parser.add_argument("--cases", choices=CASE_SETS, default=None,
                        help="request set: sample, eval or all (default: eval; all when --case is given)")
    parser.add_argument("--case", dest="case_id", default=None, metavar="CASE_ID",
                        help="process a single case")
    parser.add_argument("--sort", choices=CASE_SORT_MODES, default=NATURAL,
                        help="output row order (default: natural)")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "dataset", help="dataset directory")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output CSV path")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="cache directory for model answers, usage ledger and parsed evidence "
                             "(default: <repo>/.cache)")
    return parser


def parse_config(argv: list[str] | None = None) -> tuple[str, RunConfig]:
    args = build_parser().parse_args(argv)
    if args.cache_dir is not None:
        os.environ[CACHE_ENV] = str(args.cache_dir.resolve())
    case_set = args.cases if args.cases is not None else (CASE_SET_ALL if args.case_id else CASE_SET_EVAL)
    config = RunConfig(
        dataset_dir=args.dataset.resolve(),
        output_path=args.output.resolve(),
        strict=args.strict,
        case_set=case_set,
        case_id=args.case_id,
        sort_mode=args.sort,
    )
    return args.command, config


def run_preflight(config: RunConfig) -> int:
    report = preflight(config.dataset_dir, raise_on_error=False)
    print(format_reconciliation(report))
    if not report.ok:
        return 1
    try:
        selected = select_cases(report.dataset, config)
    except ConfigError as exc:
        print(f"\nConfiguration error: {exc}")
        return 2
    print(
        "\nRun configuration\n"
        f"  mode            {config.status_mode}\n"
        f"  case set        {config.case_set}\n"
        f"  case            {config.case_id or '(all in set)'}\n"
        f"  sort            {config.sort_mode}\n"
        f"  selected cases  {len(selected)}"
        + (f" ({selected[0].case_id} .. {selected[-1].case_id})" if selected else "")
    )
    return 0


def run_evidence(config: RunConfig) -> int:
    """Parse every evidence file and print the per-file ledger. Exit 1 if any file FAILED.

    Screenshots go through the configured vision model (code/config/models.json);
    answers are cached, and without an API key only cached answers are used.
    """
    report = preflight(config.dataset_dir, raise_on_error=False)
    if not report.ok:
        print(format_reconciliation(report))
        return 1
    ds = report.dataset
    graph = IdentityGraph.build(ds.user_identities, ds.user_audit_log)
    extractor = ImageExtractor(make_task_client(REPO_ROOT, "image_extract"))
    index = build_index(ds.evidence_files, ds.system_activity, graph, default_cache_dir(REPO_ROOT), extractor)
    print(format_evidence_ledger(index))
    return 0 if all(f.status is not FileStatus.FAILED for f in index.files) else 1


def run_audit(config: RunConfig) -> int:
    """Audit the selected cases, validate every row, write output and diagnostics."""
    report = preflight(config.dataset_dir, raise_on_error=False)
    if not report.ok:
        print(format_reconciliation(report))
        return 1
    try:
        selected = select_cases(report.dataset, config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 2
    output = config.output_path
    if output == DEFAULT_OUTPUT.resolve() and (config.case_set != CASE_SET_EVAL or config.case_id):
        output = REPO_ROOT / ".cache" / "runs" / f"output_{config.case_id or config.case_set}.csv"
    auditor = Auditor(report.dataset, REPO_ROOT)
    results = tuple(auditor.audit(r) for r in selected)
    full_eval = config.case_set == CASE_SET_EVAL and not config.case_id
    traces = TRACE_DIR if full_eval else TRACE_DIR / (config.case_id or config.case_set)
    write_traces(results, traces)
    counts = {s: sum(1 for r in results if r.status == s) for s in ("COMPLETE", "INCOMPLETE", "NOT_APPLICABLE")}
    print(f"audited {len(results)} cases: " + ", ".join(f"{k} {v}" for k, v in counts.items())
          + f"; COMPLETE_WITH_UNVERIFIED {count_unverified(results)}")
    print(f"traces: {traces}")
    try:
        enforce_mode([r.decision for r in results], config.status_mode)
    except StrictModeError as exc:
        print(f"{exc}")
        return 3
    write_output(results, output)
    errors = validate_output_file(output, [r.case_id for r in selected])
    if errors:
        print("output validation failed: " + "; ".join(errors))
        return 4
    print(f"output: {output} ({len(results)} rows, validated)")
    if full_eval and output == DEFAULT_OUTPUT.resolve():
        backup = BACKUP_DIR / "output_v1.csv"
        if not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(output, backup)
            print(f"backup: {backup}")
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        command, config = parse_config(argv)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    if command == "preflight":
        return run_preflight(config)
    if command == "evidence":
        return run_evidence(config)
    if command == "audit":
        return run_audit(config)
    return 2  # unreachable: argparse restricts command choices


if __name__ == "__main__":
    sys.exit(main())
