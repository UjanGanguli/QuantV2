# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Portfolio controls with paper trading safety as the default."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, timedelta


def _weights(values: Sequence[float]) -> list[float]:
    result = [float(value) for value in values]
    if not result or not all(math.isfinite(value) for value in result):
        raise ValueError("weights must be nonempty and finite")
    return result


def _normalize(values: Sequence[float]) -> list[float]:
    data = _weights(values)
    total = sum(data)
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    return [value / total for value in data]


def cvar(returns: Sequence[float], confidence: float = 0.95) -> float:
    """Return conditional value at risk as a positive loss estimate."""
    data = sorted(_weights(returns))
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    count = max(1, math.ceil((1.0 - confidence) * len(data)))
    return -sum(data[:count]) / count


def hrp_weights(variances: Mapping[str, float], clusters: Mapping[str, str]) -> dict[str, float]:
    """Allocate across clusters and then by inverse variance inside clusters."""
    if not variances or set(variances) != set(clusters):
        raise ValueError("variances and clusters must cover the same names")
    if any(value <= 0 for value in variances.values()):
        raise ValueError("variances must be positive")
    cluster_names = sorted(set(clusters.values()))
    cluster_share = 1.0 / len(cluster_names)
    result = {}
    for cluster in cluster_names:
        members = [name for name in variances if clusters[name] == cluster]
        inverse = {name: 1.0 / variances[name] for name in members}
        total = sum(inverse.values())
        for name in members:
            result[name] = cluster_share * inverse[name] / total
    return result


def black_litterman(prior: Sequence[float], views: Sequence[float], confidence: float) -> list[float]:
    """Blend prior returns with views and normalize as long only weights."""
    left = _weights(prior)
    right = _weights(views)
    if len(left) != len(right) or not 0 <= confidence <= 1:
        raise ValueError("prior and views must match and confidence must be a ratio")
    blended = [(1.0 - confidence) * a + confidence * b for a, b in zip(left, right)]
    shifted = [value - min(blended) + 0.01 for value in blended]
    return _normalize(shifted)


def turnover(old: Sequence[float], new: Sequence[float]) -> float:
    """Measure one way portfolio turnover."""
    left = _weights(old)
    right = _weights(new)
    if len(left) != len(right):
        raise ValueError("weight vectors must match")
    return 0.5 * sum(abs(a - b) for a, b in zip(left, right))


def liquidity_capped_weights(target: Sequence[float], caps: Sequence[float]) -> list[float]:
    """Cap target weights by liquidity and normalize the remainder."""
    left = _weights(target)
    right = _weights(caps)
    if len(left) != len(right) or any(value < 0 for value in right):
        raise ValueError("targets and caps must match and caps cannot be negative")
    return _normalize([min(a, b) for a, b in zip(left, right)])


def tax_harvest_candidates(lots: Sequence[Mapping[str, object]], minimum_loss: float) -> list[str]:
    """List lots with unrealized losses beyond a threshold for review."""
    if minimum_loss < 0:
        raise ValueError("minimum_loss cannot be negative")
    result = []
    for lot in lots:
        loss = float(lot["cost"]) - float(lot["value"])
        if loss >= minimum_loss and loss > 0:
            result.append(str(lot["symbol"]))
    return sorted(result)


def rebalance_bands(current: Sequence[float], target: Sequence[float], band: float) -> list[bool]:
    """Flag positions that drifted beyond an absolute band."""
    left = _weights(current)
    right = _weights(target)
    if len(left) != len(right) or band < 0:
        raise ValueError("weights must match and band cannot be negative")
    return [abs(a - b) > band for a, b in zip(left, right)]


def execution_schedule(quantity: float, slices: int, participation_cap: float) -> list[float]:
    """Split a paper order into equal slices under a participation cap."""
    if quantity <= 0 or slices <= 0 or not 0 < participation_cap <= 0.25:
        raise ValueError("execution inputs are invalid or unsafe")
    return [quantity / slices] * slices


def paper_guard(mode: str, live_acknowledged: bool = False) -> dict[str, object]:
    """Allow paper mode by default and require explicit live acknowledgement."""
    normalized = mode.strip().lower()
    if normalized == "paper":
        return {"allowed": True, "mode": "paper"}
    if normalized == "live" and live_acknowledged:
        return {"allowed": True, "mode": "live"}
    return {"allowed": False, "mode": normalized, "reason": "live mode needs acknowledgement"}


def gateway_order(symbol: str, quantity: float, limit_price: float, mode: str) -> dict[str, object]:
    """Validate a proposed order without sending it anywhere."""
    guard = paper_guard(mode)
    if not symbol.strip() or quantity <= 0 or limit_price <= 0:
        raise ValueError("order inputs are invalid")
    if not guard["allowed"]:
        raise ValueError(str(guard["reason"]))
    return {
        "symbol": symbol.strip().upper(),
        "quantity": quantity,
        "limit_price": limit_price,
        "mode": "paper",
        "sent": False,
    }


def margin_estimate(value: float, margin_rate: float, concentration: float) -> float:
    """Estimate margin with a concentration add on."""
    if value < 0 or not 0 <= margin_rate <= 1 or not 0 <= concentration <= 1:
        raise ValueError("margin inputs are invalid")
    return value * min(1.0, margin_rate + concentration * 0.1)


def settlement_date(trade_date: date, lag_days: int, holidays: set[date] | None = None) -> date:
    """Move forward by business days for settlement planning."""
    if lag_days < 0:
        raise ValueError("lag_days cannot be negative")
    blocked = holidays or set()
    result = trade_date
    remaining = lag_days
    while remaining:
        result += timedelta(days=1)
        if result.weekday() < 5 and result not in blocked:
            remaining -= 1
    return result
