"""Run configuration built from the command line and passed to every later stage.

``RunConfig`` is frozen: modules read it, never change it. It carries no
wall-clock values; the only notion of "now" in decision code is each case's
``audit_at``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from audit.io.loaders import Dataset, DeletionRequest
from audit.ordering import CASE_SORT_MODES, NATURAL, sort_case_ids
from audit.status import MODE_DEFAULT, MODE_STRICT

CASE_SET_SAMPLE = "sample"
CASE_SET_EVAL = "eval"
CASE_SET_ALL = "all"
CASE_SETS = (CASE_SET_SAMPLE, CASE_SET_EVAL, CASE_SET_ALL)


class ConfigError(ValueError):
    """Invalid run configuration or case selection."""


@dataclass(frozen=True)
class RunConfig:
    dataset_dir: Path
    output_path: Path
    strict: bool = False
    case_set: str = CASE_SET_EVAL  # which request file(s) to process
    case_id: str | None = None  # restrict the run to one case within case_set
    sort_mode: str = NATURAL  # output row order, see audit.ordering

    def __post_init__(self) -> None:
        if self.case_set not in CASE_SETS:
            raise ConfigError(f"unknown case set {self.case_set!r}; expected one of {CASE_SETS}")
        if self.sort_mode not in CASE_SORT_MODES:
            raise ConfigError(f"unknown sort mode {self.sort_mode!r}; expected one of {CASE_SORT_MODES}")
        if self.case_id is not None and not self.case_id.strip():
            raise ConfigError("--case must not be blank")

    @property
    def status_mode(self) -> str:
        """Mode handed to audit.status.enforce_mode."""
        return MODE_STRICT if self.strict else MODE_DEFAULT


def select_cases(dataset: Dataset, config: RunConfig) -> tuple[DeletionRequest, ...]:
    """Requests to process, in output row order. Raises ConfigError for an unknown --case."""
    pools: list[tuple[DeletionRequest, ...]] = []
    if config.case_set in (CASE_SET_SAMPLE, CASE_SET_ALL):
        pools.append(dataset.sample_deletion_requests)
    if config.case_set in (CASE_SET_EVAL, CASE_SET_ALL):
        pools.append(dataset.deletion_requests)
    by_id = {req.case_id: req for pool in pools for req in pool}
    if config.case_id is not None:
        if config.case_id not in by_id:
            raise ConfigError(f"case {config.case_id!r} is not in case set {config.case_set!r}")
        return (by_id[config.case_id],)
    return tuple(by_id[cid] for cid in sort_case_ids(by_id, mode=config.sort_mode))
