# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Research automation checks that fail closed."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import date


def golden_check(actual: object, expected: object) -> dict[str, object]:
    return {"passed": actual == expected, "actual": actual, "expected": expected}


def leakage_check(feature_time: float, label_time: float) -> dict[str, object]:
    passed = feature_time < label_time
    return {"passed": passed, "reason": "feature precedes label" if passed else "leakage risk"}


def decay_check(signal_age_days: float, half_life_days: float) -> dict[str, object]:
    if signal_age_days < 0 or half_life_days <= 0:
        raise ValueError("decay inputs are invalid")
    remaining = 0.5 ** (signal_age_days / half_life_days)
    return {"remaining": remaining, "passed": remaining >= 0.25}


def overfitting_check(train: float, test: float, limit: float = 0.5) -> dict[str, object]:
    gap = train - test
    return {"gap": gap, "passed": gap <= limit}


def reproducibility_record(seed: int, parameters: Mapping[str, object]) -> dict[str, object]:
    if seed < 0:
        raise ValueError("seed cannot be negative")
    payload = {"seed": seed, "parameters": dict(parameters)}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {**payload, "digest": digest}


def universe_check(symbols: Sequence[str], minimum: int) -> dict[str, object]:
    unique = sorted(set(symbols))
    return {"count": len(unique), "passed": len(unique) >= minimum and len(unique) == len(symbols)}


def calendar_check(day: date, holidays: set[date]) -> dict[str, object]:
    passed = day.weekday() < 5 and day not in holidays
    return {"passed": passed, "day": day.isoformat()}


def provider_check(status: str, age_minutes: float, limit_minutes: float) -> dict[str, object]:
    if age_minutes < 0 or limit_minutes <= 0:
        raise ValueError("provider timing is invalid")
    passed = status.lower() == "ok" and age_minutes <= limit_minutes
    return {"passed": passed, "status": status.lower()}


def news_check(confidence: float, age_hours: float) -> dict[str, object]:
    if not 0 <= confidence <= 1 or age_hours < 0:
        raise ValueError("news inputs are invalid")
    score = confidence * math.exp(-age_hours / 24.0)
    return {"score": score, "passed": score >= 0.4}


def cost_check(gross: float, costs: Sequence[float]) -> dict[str, object]:
    if any(cost < 0 for cost in costs):
        raise ValueError("costs cannot be negative")
    net = gross - sum(costs)
    return {"net": net, "passed": net > 0}


def capacity_check(order_value: float, daily_value: float, cap: float = 0.1) -> dict[str, object]:
    if order_value < 0 or daily_value <= 0 or not 0 < cap <= 0.25:
        raise ValueError("capacity inputs are invalid or unsafe")
    participation = order_value / daily_value
    return {"participation": participation, "passed": participation <= cap}


def stress_check(loss: float, limit: float) -> dict[str, object]:
    if loss < 0 or limit < 0:
        raise ValueError("stress inputs are invalid")
    return {"loss": loss, "passed": loss <= limit}


def visual_check(width: int, height: int, alt_text: str) -> dict[str, object]:
    passed = width >= 320 and height >= 200 and bool(alt_text.strip())
    return {"passed": passed, "width": width, "height": height}


def accessibility_check(contrast: float, labels: Sequence[str]) -> dict[str, object]:
    passed = contrast >= 4.5 and bool(labels) and all(label.strip() for label in labels)
    return {"passed": passed, "contrast": contrast}
