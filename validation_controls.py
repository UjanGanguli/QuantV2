# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Validation controls that make research claims harder to overstate."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Mapping, Sequence


def _finite(values: Sequence[float]) -> list[float]:
    result = [float(value) for value in values]
    if not result or not all(math.isfinite(value) for value in result):
        raise ValueError("values must be nonempty and finite")
    return result


def purged_split(total: int, train_end: int, embargo: int) -> tuple[list[int], list[int]]:
    """Return train and test indices separated by an embargo gap."""
    if total <= 0 or not 0 < train_end < total or embargo < 0:
        raise ValueError("split inputs are invalid")
    test_start = train_end + embargo
    if test_start >= total:
        raise ValueError("embargo leaves no test observations")
    return list(range(train_end)), list(range(test_start, total))


def combinatorial_splits(groups: int, test_groups: int) -> list[tuple[int, ...]]:
    """List test group combinations for combinatorial purged validation."""
    if groups <= 0 or not 0 < test_groups < groups:
        raise ValueError("group inputs are invalid")
    return list(itertools.combinations(range(groups), test_groups))


def reality_check(observed: float, bootstrap_maxima: Sequence[float]) -> float:
    """Estimate a reality check p value from bootstrap maxima."""
    maxima = _finite(bootstrap_maxima)
    if not math.isfinite(observed):
        raise ValueError("observed statistic must be finite")
    exceedances = sum(value >= observed for value in maxima)
    return (exceedances + 1) / (len(maxima) + 1)


def trial_registry_record(name: str, sharpe: float, prior_trials: int) -> dict[str, object]:
    """Create a deterministic record that penalizes repeated trials."""
    if not name.strip() or prior_trials < 0 or not math.isfinite(sharpe):
        raise ValueError("trial record inputs are invalid")
    penalty = math.sqrt(2.0 * math.log(prior_trials + 1)) if prior_trials else 0.0
    payload = {"name": name.strip(), "sharpe": sharpe, "prior_trials": prior_trials}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {**payload, "adjusted_sharpe": sharpe - penalty, "digest": digest}


def capacity_estimate(average_daily_value: float, participation: float) -> float:
    """Estimate tradable value at a capped participation rate."""
    if average_daily_value < 0 or not 0 <= participation <= 0.25:
        raise ValueError("capacity inputs are invalid or participation is unsafe")
    return average_daily_value * participation


def liquidity_adjusted_return(gross: float, spread: float, impact: float) -> float:
    """Subtract half spread and impact from a gross return."""
    if spread < 0 or impact < 0 or not math.isfinite(gross):
        raise ValueError("liquidity inputs are invalid")
    return gross - spread / 2.0 - impact


def tail_loss(returns: Sequence[float], confidence: float = 0.95) -> float:
    """Return average loss beyond a simple historical tail cutoff."""
    data = sorted(_finite(returns))
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    count = max(1, math.ceil((1.0 - confidence) * len(data)))
    return -sum(data[:count]) / count


def stress_loss(weights: Mapping[str, float], shocks: Mapping[str, float]) -> float:
    """Apply named shocks to matching portfolio weights."""
    if not weights or set(weights) != set(shocks):
        raise ValueError("weights and shocks must cover the same names")
    _finite(list(weights.values()))
    _finite(list(shocks.values()))
    return -sum(weights[name] * shocks[name] for name in weights)


def intraday_validation(bars: int, sessions: int, lookahead_bars: int) -> dict[str, object]:
    """Check intraday sample size and reject lookahead."""
    if bars <= 0 or sessions <= 0 or lookahead_bars < 0:
        raise ValueError("intraday inputs are invalid")
    return {
        "observations": bars * sessions,
        "valid": lookahead_bars == 0 and sessions >= 20,
        "reason": "lookahead present" if lookahead_bars else "no lookahead declared",
    }


def borrow_adjusted_return(gross: float, annual_fee: float, days: int, short_weight: float) -> float:
    """Subtract borrow cost for a short allocation."""
    if annual_fee < 0 or days < 0 or not 0 <= short_weight <= 1:
        raise ValueError("borrow inputs are invalid")
    return gross - annual_fee * days / 365.0 * short_weight


def tax_adjusted_return(gross: float, tax_rate: float, loss_offset: float = 0.0) -> float:
    """Apply a simple tax rate after an allowed loss offset."""
    if not 0 <= tax_rate <= 1 or loss_offset < 0:
        raise ValueError("tax inputs are invalid")
    taxable = max(0.0, gross - loss_offset)
    return gross - taxable * tax_rate


def active_share(weights: Sequence[float], benchmark: Sequence[float]) -> float:
    """Measure active share against benchmark weights."""
    left = _finite(weights)
    right = _finite(benchmark)
    if len(left) != len(right):
        raise ValueError("weights and benchmark must match")
    return 0.5 * sum(abs(a - b) for a, b in zip(left, right))
