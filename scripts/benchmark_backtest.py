# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
"""Performance regression guard for feature computation."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

DEFAULT_BUDGET_SECONDS = 30.0


def within_budget(elapsed: float, budget: float) -> bool:
    """Return True when elapsed time stays inside the budget."""
    return elapsed <= budget


def main() -> int:
    """Time feature computation on a larger synthetic frame."""
    from quickstart import synthetic_frame

    from quantv2.core.quant_engine import compute_features, generate_signals

    budget = float(os.environ.get("BENCHMARK_BUDGET_SECONDS", DEFAULT_BUDGET_SECONDS))
    frame = synthetic_frame(5000)
    start = time.perf_counter()
    result = generate_signals(compute_features(frame))
    elapsed = time.perf_counter() - start
    print(f"Benchmark: {len(result)} rows in {elapsed:.2f}s (budget {budget:.0f}s)")
    if result.empty or not within_budget(elapsed, budget):
        print("Performance regression guard failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
