# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT


"""Practical alpha signal helpers with bounded and validated outputs.

Every helper is a pure calculation. Nothing here places an order or
reads account data. Scores are research inputs for paper evaluation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _finite(values: Sequence[float]) -> list[float]:
    result = [float(value) for value in values]
    if not result or not all(math.isfinite(value) for value in result):
        raise ValueError("values must be nonempty and finite")
    return result


def _clamp(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("score must be finite")
    return max(-1.0, min(1.0, value))


def _mean(values: Sequence[float]) -> float:
    data = _finite(values)
    return sum(data) / len(data)


def _std(values: Sequence[float]) -> float:
    data = _finite(values)
    center = _mean(data)
    return math.sqrt(sum((value - center) ** 2 for value in data) / len(data))


def residual_momentum(asset: Sequence[float], factors: Sequence[float]) -> float:
    """Return momentum after removing a simple factor beta exposure."""
    y = _finite(asset)
    x = _finite(factors)
    if len(y) != len(x) or len(y) < 3:
        raise ValueError("asset and factors need matching length of at least 3")
    variance = _std(x) ** 2
    if variance == 0:
        raise ValueError("factors must vary")
    beta = sum((a - _mean(y)) * (b - _mean(x)) for a, b in zip(y, x)) / (
        len(y) * variance
    )
    residuals = [a - beta * b for a, b in zip(y, x)]
    scale = _std(residuals) or 1.0
    return _clamp(_mean(residuals) / scale)


def earnings_drift(surprise: float, days_since: int, half_life: float = 20.0) -> float:
    """Decay an earnings surprise score as the announcement ages."""
    if days_since < 0 or half_life <= 0:
        raise ValueError("days_since cannot be negative and half_life must be positive")
    return _clamp(float(surprise) * 0.5 ** (days_since / half_life))


def delivery_signal(delivery_ratio: float, baseline: float) -> float:
    """Compare delivery participation with its normal baseline."""
    if not 0 <= delivery_ratio <= 1 or not 0 < baseline <= 1:
        raise ValueError("delivery values must be ratios")
    return _clamp((delivery_ratio - baseline) / baseline)


def futures_basis(future_price: float, spot_price: float, fair_basis: float) -> float:
    """Score futures basis relative to a supplied fair basis estimate."""
    if spot_price <= 0 or future_price <= 0:
        raise ValueError("prices must be positive")
    observed = (future_price - spot_price) / spot_price
    return _clamp((observed - fair_basis) * 20.0)


def options_skew(call_iv: float, put_iv: float) -> float:
    """Return a bounded put and call implied volatility skew score."""
    if call_iv <= 0 or put_iv <= 0:
        raise ValueError("implied volatility must be positive")
    return _clamp((put_iv - call_iv) / max(call_iv, put_iv))


def intraday_pairs(spread: Sequence[float], entry_z: float = 2.0) -> float:
    """Score mean reversion for an intraday pair spread."""
    data = _finite(spread)
    if len(data) < 3 or entry_z <= 0:
        raise ValueError("spread needs at least 3 values and entry_z must be positive")
    deviation = _std(data)
    if deviation == 0:
        return 0.0
    zscore = (data[-1] - _mean(data)) / deviation
    return _clamp(-zscore / entry_z)


def volatility_signal(realized: float, implied: float) -> float:
    """Compare realized volatility with implied volatility."""
    if realized < 0 or implied <= 0:
        raise ValueError("volatility values are invalid")
    return _clamp((implied - realized) / implied)


def news_signal(sentiment: float, confidence: float, age_hours: float) -> float:
    """Weight news sentiment by confidence and freshness."""
    if not -1 <= sentiment <= 1 or not 0 <= confidence <= 1 or age_hours < 0:
        raise ValueError("news inputs are out of range")
    return _clamp(sentiment * confidence * math.exp(-age_hours / 24.0))


def crowding_signal(ownership: float, short_interest: float, volume_ratio: float) -> float:
    """Penalize crowded ownership and crowded short positioning."""
    values = _finite([ownership, short_interest, volume_ratio])
    if any(value < 0 for value in values):
        raise ValueError("crowding inputs cannot be negative")
    pressure = ownership + short_interest + max(0.0, volume_ratio - 1.0) * 0.1
    return _clamp(1.0 - pressure)


def regime_signal(trend: float, volatility: float, breadth: float) -> float:
    """Combine trend and breadth while reducing exposure in high volatility."""
    if volatility < 0 or not -1 <= breadth <= 1:
        raise ValueError("regime inputs are out of range")
    return _clamp((trend + breadth) / (2.0 + volatility))


def decay_adjusted_signal(signal: float, age_days: float, half_life: float) -> float:
    """Apply exponential decay to any stale signal."""
    if age_days < 0 or half_life <= 0:
        raise ValueError("age and half_life are invalid")
    return _clamp(signal * 0.5 ** (age_days / half_life))


def event_signal(impact: float, probability: float, days_until: int) -> float:
    """Weight an expected event impact by probability and proximity."""
    if not 0 <= probability <= 1 or days_until < 0:
        raise ValueError("event inputs are out of range")
    proximity = 1.0 / (1.0 + days_until / 30.0)
    return _clamp(impact * probability * proximity)
