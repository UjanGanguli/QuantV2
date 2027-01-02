# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Liquidity capacity limits based on rolling median traded value participation."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def compute_rolling_median_traded_value(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Compute rolling median daily traded value (Close * Volume) using strictly prior dates.

    Shifts by 1 bar before taking the rolling median so that trade date `t`
    only uses traded-value observations strictly dated before `t`.
    """
    if df is None or df.empty or "Close" not in df.columns or "Volume" not in df.columns:
        return pd.Series(dtype=float)
    traded_value = (df["Close"].astype(float) * df["Volume"].astype(float)).clip(lower=0.0)
    win = max(int(window), 1)
    prior_tv = traded_value.shift(1)
    return prior_tv.rolling(window=win, min_periods=1).median().fillna(0.0)


def estimate_days_to_trade(
    order_value: float,
    median_traded_value: float,
    participation_rate: Optional[float],
) -> float:
    """Estimate trading sessions required to build or exit an order at a participation rate."""
    abs_order = abs(float(order_value))
    if abs_order <= 0.0:
        return 0.0
    if participation_rate is None:
        return 1.0
    rate = float(participation_rate)
    if rate <= 0.0 or median_traded_value <= 0.0:
        return float("inf")
    daily_capacity = float(median_traded_value) * rate
    if daily_capacity <= 0.0:
        return float("inf")
    return float(abs_order / daily_capacity)


def apply_participation_cap(
    target_orders: Dict[str, float],
    median_traded_values: Dict[str, float],
    participation_rate: Optional[float],
    carry_forward: Optional[Dict[str, float]] = None,
) -> dict:
    """Cap signed order values by `participation_rate * median_traded_value` and track remainders."""
    pending = dict(carry_forward or {})
    all_names = list(dict.fromkeys(list(target_orders.keys()) + list(pending.keys())))

    if participation_rate is None:
        filled = {name: float(target_orders.get(name, 0.0)) + float(pending.get(name, 0.0)) for name in all_names}
        participation = {
            name: (
                abs(filled[name]) / float(median_traded_values.get(name, 0.0)) * 100.0
                if float(median_traded_values.get(name, 0.0)) > 0.0
                else 0.0
            )
            for name in all_names
        }
        return {
            "status": "uncapped",
            "blocked": False,
            "blocked_reason": "",
            "participation_rate": None,
            "filled_orders": filled,
            "unfilled_remainder": {},
            "participation_by_name": participation,
            "clipped_by_name": {name: False for name in all_names},
            "clipped_count": 0,
            "days_to_trade": {name: (1.0 if abs(filled[name]) > 0 else 0.0) for name in all_names},
        }

    rate = float(participation_rate)
    if rate <= 0.0:
        remainders = {}
        days_map = {}
        for name in all_names:
            desired = float(target_orders.get(name, 0.0)) + float(pending.get(name, 0.0))
            if abs(desired) > 1e-9:
                remainders[name] = desired
                days_map[name] = float("inf")
            else:
                days_map[name] = 0.0
        return {
            "status": "blocked",
            "blocked": True,
            "blocked_reason": "Participation rate is 0%; new orders are blocked by liquidity capacity limits.",
            "participation_rate": 0.0,
            "filled_orders": {name: 0.0 for name in all_names},
            "unfilled_remainder": remainders,
            "participation_by_name": {name: 0.0 for name in all_names},
            "clipped_by_name": {name: abs(remainders.get(name, 0.0)) > 1e-9 for name in all_names},
            "clipped_count": sum(1 for v in remainders.values() if abs(v) > 1e-9),
            "days_to_trade": days_map,
        }

    filled: Dict[str, float] = {}
    remainders: Dict[str, float] = {}
    participation: Dict[str, float] = {}
    clipped: Dict[str, bool] = {}
    days_map: Dict[str, float] = {}
    clipped_count = 0

    for name in all_names:
        desired = float(target_orders.get(name, 0.0)) + float(pending.get(name, 0.0))
        med_tv = max(float(median_traded_values.get(name, 0.0)), 0.0)
        cap_val = med_tv * rate
        abs_desired = abs(desired)

        if abs_desired <= 1e-9:
            filled[name] = 0.0
            participation[name] = 0.0
            clipped[name] = False
            days_map[name] = 0.0
            continue

        if abs_desired > cap_val + 1e-9:
            signed_fill = float(np.sign(desired)) * cap_val
            rem = desired - signed_fill
            filled[name] = signed_fill
            remainders[name] = rem
            clipped[name] = True
            clipped_count += 1
        else:
            filled[name] = desired
            clipped[name] = False

        participation[name] = (abs(filled[name]) / med_tv * 100.0) if med_tv > 0.0 else 0.0
        days_map[name] = estimate_days_to_trade(abs_desired, med_tv, rate)

    return {
        "status": "capped",
        "blocked": False,
        "blocked_reason": "",
        "participation_rate": rate,
        "filled_orders": filled,
        "unfilled_remainder": remainders,
        "participation_by_name": participation,
        "clipped_by_name": clipped,
        "clipped_count": clipped_count,
        "days_to_trade": days_map,
    }
