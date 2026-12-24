# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
"""Verify the latest benchmark market bar is recent."""

from __future__ import annotations

import sys
from datetime import date

MAX_AGE_DAYS = 6
TICKER = "^NSEI"


def age_days(latest: date, today: date) -> int:
    """Return calendar days between the latest bar and today."""
    return (today - latest).days


def is_fresh(latest: date, today: date, max_age: int = MAX_AGE_DAYS) -> bool:
    """Allow weekends and exchange holidays within the age budget."""
    return 0 <= age_days(latest, today) <= max_age


def main() -> int:
    """Download a short benchmark window and check its last date."""
    import yfinance as yf

    frame = yf.download(TICKER, period="1mo", interval="1d", progress=False)
    if frame.empty:
        print(f"No data returned for {TICKER}")
        return 1
    latest = frame.index.max().date()
    today = date.today()
    print(f"Latest {TICKER} bar: {latest} (age {age_days(latest, today)} days)")
    if not is_fresh(latest, today):
        print("Market data looks stale")
        return 1
    print("Market data is fresh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
