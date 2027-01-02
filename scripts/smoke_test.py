# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
"""Scheduled offline smoke test for the core backtest path."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))


def main() -> int:
    """Run features, signals and a small backtest on synthetic data."""
    from quickstart import synthetic_frame

    from quantv2.core.quant_engine import BacktestConfig, compute_features, generate_signals, run_backtest

    frame = generate_signals(compute_features(synthetic_frame(400)))
    result = run_backtest(frame, BacktestConfig(mc_exit_sims=50))
    equity = result.get("equity")
    equity_points = len(equity) if equity is not None else 0
    if len(frame) < 100:
        print("Smoke test failed: too few feature rows")
        return 1
    print(f"Smoke test ok: {len(frame)} rows, equity points {equity_points}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
