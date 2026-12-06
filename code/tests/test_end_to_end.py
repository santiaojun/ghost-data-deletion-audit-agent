"""Full-run determinism and the custom evaluation cases (Prompts 8 and 9)."""

from __future__ import annotations

import importlib.util
import sys

import pytest

from conftest import CODE_DIR, REAL_DATASET

needs_dataset = pytest.mark.skipif(not REAL_DATASET.is_dir(), reason="participant dataset not present")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@needs_dataset
def test_two_full_runs_are_byte_identical(tmp_path):
    main_mod = _load("main_e2e", CODE_DIR / "main.py")
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    assert main_mod.main(["audit", "--output", str(first)]) == 0
    assert main_mod.main(["audit", "--output", str(second)]) == 0
    data = first.read_bytes()
    assert data == second.read_bytes()
    assert data.count(b"\ncase_") == 518


@needs_dataset
@pytest.mark.parametrize("index", range(6))
def test_custom_case(index):
    custom = _load("custom_cases_e2e", CODE_DIR / "evaluation" / "custom_cases.py")
    case = custom.CASES[index]
    assert custom.run_case(case) == case["expected"]


@needs_dataset
def test_metamorphic_transforms_leave_output_identical():
    meta = _load("metamorphic_e2e", CODE_DIR / "evaluation" / "metamorphic.py")
    results = meta.run_all()
    assert [(name, same) for name, _, same, _ in results] == [(t.__name__, True) for t in meta.TRANSFORMS]
