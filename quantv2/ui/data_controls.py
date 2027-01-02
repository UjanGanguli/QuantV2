# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Data controls for point in time research and auditable records."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import date, timedelta


def membership_as_of(records: Sequence[Mapping[str, object]], as_of: date) -> list[str]:
    """Return symbols whose membership interval covers a date."""
    members = []
    for record in records:
        start = record["start"]
        end = record.get("end")
        if not isinstance(start, date) or (end is not None and not isinstance(end, date)):
            raise ValueError("membership dates must be date values")
        if start <= as_of and (end is None or as_of < end):
            members.append(str(record["symbol"]))
    return sorted(members)


def reconcile(left: Mapping[str, float], right: Mapping[str, float], tolerance: float) -> dict[str, object]:
    """Compare two numeric snapshots and report every mismatch."""
    if tolerance < 0:
        raise ValueError("tolerance cannot be negative")
    names = sorted(set(left) | set(right))
    mismatches = [
        name
        for name in names
        if name not in left or name not in right or abs(left[name] - right[name]) > tolerance
    ]
    return {"matched": not mismatches, "mismatches": mismatches}


def ledger_entry(previous_digest: str, payload: Mapping[str, object]) -> dict[str, object]:
    """Create a hash chained ledger entry from a JSON safe payload."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(previous_digest.encode() + encoded).hexdigest()
    return {"previous": previous_digest, "payload": dict(payload), "digest": digest}


def valid_isin(value: str) -> bool:
    """Validate ISIN shape and its Luhn style check digit."""
    if not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}[0-9]", value):
        return False
    digits = "".join(str(int(char, 36)) for char in value)
    total = 0
    for index, char in enumerate(reversed(digits)):
        number = int(char)
        if index % 2 == 1:
            number *= 2
            if number > 9:
                number -= 9
        total += number
    return total % 10 == 0


def contract_roll(days_to_expiry: int, roll_window: int, liquidity_ratio: float) -> dict[str, object]:
    """Decide whether a futures contract should roll."""
    if days_to_expiry < 0 or roll_window < 0 or liquidity_ratio < 0:
        raise ValueError("contract inputs are invalid")
    should_roll = days_to_expiry <= roll_window or liquidity_ratio < 0.5
    return {"roll": should_roll, "days_to_expiry": days_to_expiry}


def anomaly_score(value: float, history: Sequence[float]) -> float:
    """Return a robust distance from the historical median."""
    data = sorted(float(item) for item in history)
    if len(data) < 3 or not all(math.isfinite(item) for item in data):
        raise ValueError("history needs at least three finite values")
    median = data[len(data) // 2] if len(data) % 2 else (data[len(data) // 2 - 1] + data[len(data) // 2]) / 2
    deviations = sorted(abs(item - median) for item in data)
    mad = deviations[len(deviations) // 2] or 1.0
    return abs(value - median) / mad


def consensus_revision(old: float, new: float, analysts: int) -> float:
    """Score a consensus revision with analyst coverage weight."""
    if analysts <= 0 or old == 0:
        raise ValueError("consensus inputs are invalid")
    return (new - old) / abs(old) * min(1.0, analysts / 10.0)


def lake_partition(dataset: str, day: date) -> str:
    """Build a deterministic partition path for a dataset and day."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", dataset):
        raise ValueError("dataset name is invalid")
    return f"{dataset}/year={day.year}/month={day.month:02d}/day={day.day:02d}"


def business_days(start: date, count: int, holidays: set[date] | None = None) -> list[date]:
    """List upcoming business days while skipping supplied holidays."""
    if count < 0:
        raise ValueError("count cannot be negative")
    blocked = holidays or set()
    result = []
    current = start
    while len(result) < count:
        current += timedelta(days=1)
        if current.weekday() < 5 and current not in blocked:
            result.append(current)
    return result


def restatement_diff(old: Mapping[str, float], new: Mapping[str, float]) -> dict[str, float]:
    """Return changed values between two published snapshots."""
    return {
        name: new[name] - old.get(name, 0.0)
        for name in sorted(set(old) | set(new))
        if old.get(name) != new.get(name)
    }


def freshness_status(age_minutes: float, limit_minutes: float) -> dict[str, object]:
    """Classify data freshness against a stated limit."""
    if age_minutes < 0 or limit_minutes <= 0:
        raise ValueError("freshness inputs are invalid")
    return {"fresh": age_minutes <= limit_minutes, "age_minutes": age_minutes}


def lineage_record(dataset: str, sources: Sequence[str], transform: str) -> dict[str, object]:
    """Create a compact lineage record with a deterministic digest."""
    if not dataset.strip() or not sources or not transform.strip():
        raise ValueError("lineage inputs are incomplete")
    payload = {"dataset": dataset, "sources": list(sources), "transform": transform}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {**payload, "digest": digest}
