# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Product helpers for clear research presentation and safe exploration."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence


def _finite(values: Sequence[float]) -> list[float]:
    result = [float(value) for value in values]
    if not result or not all(math.isfinite(value) for value in result):
        raise ValueError("values must be nonempty and finite")
    return result


def comparison_table(rows: Mapping[str, Mapping[str, float]]) -> list[dict[str, object]]:
    """Flatten strategy metrics into sorted comparison rows."""
    if not rows:
        raise ValueError("comparison needs at least one row")
    return [{"name": name, **dict(rows[name])} for name in sorted(rows)]


def explainability(contributions: Mapping[str, float]) -> list[dict[str, object]]:
    """Rank feature contributions by absolute size with share of total."""
    if not contributions:
        raise ValueError("contributions cannot be empty")
    _finite(list(contributions.values()))
    total = sum(abs(value) for value in contributions.values()) or 1.0
    ranked = sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True)
    return [{"feature": name, "value": value, "share": abs(value) / total} for name, value in ranked]


def scenario_value(value: float, shocks: Sequence[float]) -> list[float]:
    """Apply return shocks to a starting value."""
    if value < 0:
        raise ValueError("value cannot be negative")
    return [value * (1.0 + shock) for shock in _finite(shocks)]


def alert_status(value: float, lower: float, upper: float) -> dict[str, object]:
    """Classify a metric against lower and upper alert bounds."""
    if lower > upper or not math.isfinite(value):
        raise ValueError("alert inputs are invalid")
    state = "low" if value < lower else "high" if value > upper else "normal"
    return {"state": state, "alert": state != "normal"}


def benchmark_excess(strategy: Sequence[float], benchmark: Sequence[float]) -> dict[str, float]:
    """Summarize excess return and hit rate against a benchmark."""
    left = _finite(strategy)
    right = _finite(benchmark)
    if len(left) != len(right):
        raise ValueError("strategy and benchmark must match")
    excess = [a - b for a, b in zip(left, right)]
    return {"mean_excess": sum(excess) / len(excess), "hit_rate": sum(v > 0 for v in excess) / len(excess)}


def tearsheet(returns: Sequence[float]) -> dict[str, float]:
    """Build a compact tearsheet from periodic returns."""
    data = _finite(returns)
    wealth = 1.0
    peak = 1.0
    max_drawdown = 0.0
    for value in data:
        wealth *= 1.0 + value
        peak = max(peak, wealth)
        max_drawdown = min(max_drawdown, wealth / peak - 1.0)
    mean = sum(data) / len(data)
    variance = sum((value - mean) ** 2 for value in data) / len(data)
    return {"total_return": wealth - 1.0, "mean": mean, "volatility": math.sqrt(variance), "max_drawdown": max_drawdown}


def journal_entry(title: str, thesis: str, risk: str) -> dict[str, str]:
    """Validate a decision journal entry before storage."""
    fields = {"title": title.strip(), "thesis": thesis.strip(), "risk": risk.strip()}
    if not all(fields.values()):
        raise ValueError("journal title and thesis and risk are required")
    return fields


def palette_search(commands: Sequence[str], query: str) -> list[str]:
    """Search command palette entries by case insensitive substring."""
    needle = query.strip().lower()
    if not needle:
        return list(commands)
    return [command for command in commands if needle in command.lower()]


def mobile_summary(text: str, limit: int = 120) -> str:
    """Trim a summary for small screens without splitting the final word."""
    if limit < 20:
        raise ValueError("limit is too small")
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[:limit].rsplit(" ", 1)[0] + "..."


def sandbox_guard(action: str, mode: str) -> dict[str, object]:
    """Allow exploration only inside an explicit sandbox mode."""
    allowed_actions = {"simulate", "compare", "export"}
    allowed = mode.strip().lower() == "sandbox" and action.strip().lower() in allowed_actions
    return {"allowed": allowed, "action": action.strip().lower(), "mode": mode.strip().lower()}


def uncertainty_interval(estimate: float, standard_error: float, z: float = 1.96) -> tuple[float, float]:
    """Return a symmetric uncertainty interval."""
    if standard_error < 0 or z < 0 or not math.isfinite(estimate):
        raise ValueError("uncertainty inputs are invalid")
    margin = z * standard_error
    return estimate - margin, estimate + margin


def provenance_record(source: str, version: str, parameters: Mapping[str, object]) -> dict[str, object]:
    """Create a provenance record with a deterministic parameter digest."""
    if not source.strip() or not version.strip():
        raise ValueError("source and version are required")
    payload = {"source": source, "version": version, "parameters": dict(parameters)}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {**payload, "digest": digest}
