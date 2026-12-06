"""The only wall-clock reads in the audit package (plan rule 12.3).

Used for usage-ledger timestamps, call latency and retry back-off: run
metadata, never decision input and never written to output.csv.
"""

from __future__ import annotations

import time


def wall_time() -> float:
    return time.time()


def monotonic() -> float:
    return time.monotonic()


def sleep(seconds: float) -> None:
    time.sleep(seconds)
