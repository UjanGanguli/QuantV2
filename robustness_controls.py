# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Robustness checks for strategy research."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def _data(values: Sequence[float]) -> list[float]:
    result = [float(value) for value in values]
    if not result or not all(math.isfinite(value) for value in result):
        raise ValueError("values must be nonempty and finite")
    return result


def overfitting_gap(train_score: float, test_score: float) -> dict[str, object]:
    gap = train_score - test_score
    return {"gap": gap, "warning": gap > 0.5}


def reality_adjustment(sharpe: float, trials: int) -> float:
    if trials < 0:
        raise ValueError("trials cannot be negative")
    penalty = math.sqrt(2.0 * math.log(trials + 1)) if trials else 0.0
    return sharpe - penalty


def plateau_score(scores: Sequence[float]) -> float:
    data = _data(scores)
    return min(data) / max(data) if max(data) > 0 else 0.0


def lag_sensitivity(base: float, lagged: float) -> float:
    if base == 0:
        raise ValueError("base cannot be zero")
    return abs(base - lagged) / abs(base)


def excursion_stats(returns: Sequence[float]) -> dict[str, float]:
    data = _data(returns)
    wealth = peak = 1.0
    worst = 0.0
    underwater = longest = 0
    for value in data:
        wealth *= 1.0 + value
        peak = max(peak, wealth)
        worst = min(worst, wealth / peak - 1.0)
        underwater = underwater + 1 if wealth < peak else 0
        longest = max(longest, underwater)
    return {"max_drawdown": worst, "longest_underwater": float(longest)}


def sequence_risk(returns: Sequence[float], withdrawal: float) -> float:
    if withdrawal < 0:
        raise ValueError("withdrawal cannot be negative")
    wealth = 1.0
    for value in _data(returns):
        wealth = wealth * (1.0 + value) - withdrawal
    return wealth


def regime_breaks(values: Sequence[float], threshold: float) -> list[int]:
    data = _data(values)
    return [i for i in range(1, len(data)) if abs(data[i] - data[i - 1]) > threshold]


def factor_exposure(asset: Sequence[float], factor: Sequence[float]) -> float:
    y = _data(asset)
    x = _data(factor)
    if len(y) != len(x) or len(y) < 3:
        raise ValueError("series must match with at least three values")
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    variance = sum((value - mean_x) ** 2 for value in x)
    if variance == 0:
        raise ValueError("factor must vary")
    return sum((a - mean_y) * (b - mean_x) for a, b in zip(y, x)) / variance


def holdings_overlap(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    names = set(left) | set(right)
    return sum(min(left.get(name, 0.0), right.get(name, 0.0)) for name in names)


def parity_weights(volatilities: Mapping[str, float]) -> dict[str, float]:
    if not volatilities or any(value <= 0 for value in volatilities.values()):
        raise ValueError("volatilities must be positive")
    inverse = {name: 1.0 / value for name, value in volatilities.items()}
    total = sum(inverse.values())
    return {name: value / total for name, value in inverse.items()}


def stress_grid(weights: Sequence[float], shocks: Sequence[Sequence[float]]) -> list[float]:
    base = _data(weights)
    results = []
    for shock in shocks:
        values = _data(shock)
        if len(values) != len(base):
            raise ValueError("shock vectors must match weights")
        results.append(sum(a * b for a, b in zip(base, values)))
    return results


def tax_drag(gross: float, turnover: float, tax_rate: float) -> float:
    if turnover < 0 or not 0 <= tax_rate <= 1:
        raise ValueError("tax inputs are invalid")
    return gross - max(0.0, gross) * turnover * tax_rate
