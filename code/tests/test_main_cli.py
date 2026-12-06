"""CLI parsing into RunConfig and the preflight-only entry point."""

import dataclasses
import importlib.util
import re

import pytest

from audit.config import ConfigError, RunConfig, select_cases
from audit.io.loaders import load_dataset
from audit.status import MODE_DEFAULT, MODE_STRICT
from conftest import CODE_DIR, REAL_DATASET, REQ_HEADER, write_dataset

_spec = importlib.util.spec_from_file_location("audit_main", CODE_DIR / "main.py")
main_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(main_mod)


def parse(*argv):
    return main_mod.parse_config(list(argv))


def test_strict_is_parsed_into_run_config():
    command, cfg = parse("--strict")
    assert command == "audit"
    assert isinstance(cfg, RunConfig)
    assert cfg.strict is True and cfg.status_mode == MODE_STRICT


def test_defaults():
    command, cfg = parse()
    assert command == "audit"
    assert cfg.strict is False and cfg.status_mode == MODE_DEFAULT
    assert cfg.case_set == "eval" and cfg.case_id is None and cfg.sort_mode == "natural"
    assert cfg.output_path.name == "output.csv" and cfg.output_path.parent == CODE_DIR.parent


def test_all_flags_parsed():
    _, cfg = parse("preflight", "--cases", "sample", "--case", "case_09", "--sort", "lexicographic")
    assert (cfg.case_set, cfg.case_id, cfg.sort_mode) == ("sample", "case_09", "lexicographic")


def test_case_without_cases_searches_all_sets():
    _, cfg = parse("--case", "case_09")
    assert cfg.case_set == "all"


@pytest.mark.parametrize("argv", [["--cases", "test"], ["--sort", "random"], ["run"]])
def test_invalid_choices_rejected(argv):
    with pytest.raises(SystemExit):
        parse(*argv)


def test_run_config_is_frozen_and_validated(tmp_path):
    cfg = RunConfig(dataset_dir=tmp_path, output_path=tmp_path / "o.csv")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.strict = True  # type: ignore[misc]
    with pytest.raises(ConfigError):
        RunConfig(dataset_dir=tmp_path, output_path=tmp_path / "o.csv", sort_mode="random")
    with pytest.raises(ConfigError):
        RunConfig(dataset_dir=tmp_path, output_path=tmp_path / "o.csv", case_set="test")
    with pytest.raises(ConfigError):
        RunConfig(dataset_dir=tmp_path, output_path=tmp_path / "o.csv", case_id="  ")


def _rows(*ids):
    return REQ_HEADER + "".join(
        f"{i},a@x.com,2026-01-01T00:00:00Z,COMPLETE,2026-01-02T00:00:00Z,2026-01-03T00:00:00Z,delete\n" for i in ids
    )


def test_select_cases_order_and_sets(tmp_path):
    root = write_dataset(tmp_path, {"deletion_requests.csv": _rows("case_100", "case_33", "case_99")})
    ds = load_dataset(root)
    base = dict(dataset_dir=root, output_path=root / "o.csv")
    natural = select_cases(ds, RunConfig(**base))
    assert [r.case_id for r in natural] == ["case_33", "case_99", "case_100"]
    lexi = select_cases(ds, RunConfig(**base, sort_mode="lexicographic"))
    assert [r.case_id for r in lexi] == ["case_100", "case_33", "case_99"]
    assert [r.case_id for r in select_cases(ds, RunConfig(**base, case_set="sample"))] == ["case_01"]
    assert len(select_cases(ds, RunConfig(**base, case_set="all"))) == 4
    assert [r.case_id for r in select_cases(ds, RunConfig(**base, case_set="all", case_id="case_99"))] == ["case_99"]
    with pytest.raises(ConfigError):
        select_cases(ds, RunConfig(**base, case_set="sample", case_id="case_99"))


def test_main_preflight_on_mini_dataset(mini_dataset, capsys):
    assert main_mod.main(["preflight", "--dataset", str(mini_dataset), "--strict"]) == 0
    out = capsys.readouterr().out
    assert "Result: PASS" in out and "mode            strict" in out


def test_main_unknown_case_returns_error(mini_dataset, capsys):
    assert main_mod.main(["preflight", "--dataset", str(mini_dataset), "--case", "case_404"]) == 2
    assert "Configuration error" in capsys.readouterr().out


def test_main_failed_preflight_returns_1(tmp_path, capsys):
    write_dataset(tmp_path, evidence={})  # manifest file missing on disk
    assert main_mod.main(["preflight", "--dataset", str(tmp_path)]) == 1


@pytest.mark.skipif(not REAL_DATASET.is_dir(), reason="participant dataset not present")
def test_main_preflight_real_dataset(capsys):
    assert main_mod.main(["preflight"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"selected cases\s+518 \(case_33 \.\. case_550\)", out)


WALL_CLOCK = re.compile(r"\b(datetime\.now|datetime\.utcnow|datetime\.today|date\.today|time\.time|time\.monotonic)\s*\(")


def test_entry_point_reads_no_wall_clock():
    assert not WALL_CLOCK.search((CODE_DIR / "main.py").read_text(encoding="utf-8"))
