# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
"""Offline quickstart example using synthetic OHLCV data."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def synthetic_frame(rows: int = 300):
    """Build a deterministic synthetic OHLCV frame."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(42)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, rows)))
    index = pd.bdate_range("2024-01-01", periods=rows)
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(100_000, 500_000, rows),
        },
        index=index,
    )


def main() -> int:
    """Compute features and signals, then print the latest row."""
    from quantv2.core.quant_engine import compute_features, generate_signals

    result = generate_signals(compute_features(synthetic_frame()))
    if result.empty or "signal" not in result.columns:
        print("Quickstart produced no signals")
        return 1
    latest = result.iloc[-1]
    print(
        f"Quickstart ok: {len(result)} rows, latest close {latest['Close']:.2f}, "
        f"signal {int(latest['signal'])}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
