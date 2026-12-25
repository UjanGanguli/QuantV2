# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Overlay and allocation controls with conservative caps."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence


def _data(values: Sequence[float]) -> list[float]:
    result = [float(value) for value in values]
    if not result or not all(math.isfinite(value) for value in result):
        raise ValueError("values must be nonempty and finite")
    return result


def leverage_cap(weights: Sequence[float], cap: float) -> list[float]:
    data = _data(weights)
    if cap <= 0 or cap > 2:
        raise ValueError("leverage cap is unsafe")
    gross = sum(abs(value) for value in data)
    scale = min(1.0, cap / gross) if gross else 1.0
    return [value * scale for value in data]


def overlay_weight(base: float, signal: float, strength: float) -> float:
    if not 0 <= strength <= 0.5:
        raise ValueError("overlay strength is unsafe")
    return base + max(-1.0, min(1.0, signal)) * strength


def volatility_target(realized: float, target: float, cap: float = 1.5) -> float:
    if realized <= 0 or target <= 0 or cap <= 0:
        raise ValueError("volatility inputs are invalid")
    return min(cap, target / realized)


def breadth_score(advancers: int, decliners: int) -> float:
    if advancers < 0 or decliners < 0 or advancers + decliners == 0:
        raise ValueError("breadth inputs are invalid")
    return (advancers - decliners) / (advancers + decliners)


def rotation_rank(scores: Mapping[str, float], limit: int) -> list[str]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    return [name for name, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]]


def crisis_guard(drawdown: float, volatility: float) -> dict[str, object]:
    if drawdown > 0 or volatility < 0:
        raise ValueError("crisis inputs are invalid")
    scale = 0.5 if drawdown <= -0.15 or volatility >= 0.4 else 1.0
    return {"scale": scale, "crisis": scale < 1.0}


def registry_record(name: str, parameters: Mapping[str, object]) -> dict[str, object]:
    if not name.strip():
        raise ValueError("name is required")
    payload = {"name": name, "parameters": dict(parameters)}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {**payload, "digest": digest}


def blender_weights(signals: Mapping[str, Sequence[float]], weights: Mapping[str, float]) -> list[float]:
    if not signals or set(signals) != set(weights):
        raise ValueError("signals and weights must match")
    lengths = {len(_data(values)) for values in signals.values()}
    if len(lengths) != 1:
        raise ValueError("signal lengths must match")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("blend weights must sum to a positive value")
    size = lengths.pop()
    return [sum(signals[name][i] * weights[name] for name in signals) / total for i in range(size)]


def neutral_weights(scores: Sequence[float]) -> list[float]:
    data = _data(scores)
    centered = [value - sum(data) / len(data) for value in data]
    gross = sum(abs(value) for value in centered)
    return [value / gross for value in centered] if gross else [0.0] * len(data)


def decay_weights(count: int, half_life: float) -> list[float]:
    if count <= 0 or half_life <= 0:
        raise ValueError("decay inputs are invalid")
    raw = [0.5 ** (index / half_life) for index in range(count)]
    total = sum(raw)
    return [value / total for value in raw]


def event_window(days_until: int, window: int) -> dict[str, object]:
    if days_until < 0 or window < 0:
        raise ValueError("event inputs are invalid")
    return {"inside": days_until <= window, "scale": 0.5 if days_until <= window else 1.0}


def property_invariants(weights: Sequence[float], cap: float) -> bool:
    data = _data(weights)
    return sum(abs(value) for value in data) <= cap + 1e-9 and all(abs(value) <= 1 for value in data)


def golden_snapshot(values: Mapping[str, float], precision: int = 6) -> dict[str, float]:
    if precision < 0 or precision > 12:
        raise ValueError("precision is invalid")
    return {name: round(float(values[name]), precision) for name in sorted(values)}
