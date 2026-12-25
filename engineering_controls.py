# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Engineering controls for safer packages and services and releases."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence

SECRET_KEYS = {"password", "token", "secret", "api_key", "authorization"}


def package_metadata(name: str, version: str, license_name: str) -> dict[str, str]:
    """Validate basic package metadata before release."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("package name is invalid")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version) or not license_name.strip():
        raise ValueError("version and license are required")
    return {"name": name, "version": version, "license": license_name.strip()}


def model_record(name: str, version: str, metrics: Mapping[str, float]) -> dict[str, object]:
    """Create a model registry record with a metric digest."""
    if not name.strip() or not version.strip() or not metrics:
        raise ValueError("model record is incomplete")
    payload = {"name": name, "version": version, "metrics": dict(metrics)}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {**payload, "digest": digest}


def property_check(values: Sequence[float], lower: float, upper: float) -> bool:
    """Check a numeric property across generated examples."""
    if lower > upper:
        raise ValueError("bounds are invalid")
    return all(lower <= value <= upper for value in values)


def golden_compare(actual: object, expected: object) -> dict[str, object]:
    """Compare a golden snapshot with a clear mismatch result."""
    return {"matched": actual == expected, "actual": actual, "expected": expected}


def mutation_score(killed: int, total: int) -> float:
    """Return the share of mutants killed by tests."""
    if total <= 0 or not 0 <= killed <= total:
        raise ValueError("mutation counts are invalid")
    return killed / total


def performance_budget(duration_ms: float, budget_ms: float) -> dict[str, object]:
    """Classify a measured duration against a budget."""
    if duration_ms < 0 or budget_ms <= 0:
        raise ValueError("performance inputs are invalid")
    return {"within_budget": duration_ms <= budget_ms, "headroom_ms": budget_ms - duration_ms}


def job_retry_plan(attempts: int, base_seconds: float) -> list[float]:
    """Build capped exponential retry delays for background jobs."""
    if attempts < 0 or attempts > 5 or base_seconds <= 0:
        raise ValueError("retry inputs are invalid or unsafe")
    return [min(300.0, base_seconds * (2**index)) for index in range(attempts)]


def api_envelope(data: object, request_id: str, ok: bool = True) -> dict[str, object]:
    """Wrap API data with a request identifier and status."""
    if not request_id.strip():
        raise ValueError("request_id is required")
    return {"ok": ok, "request_id": request_id, "data": data}


def observability_record(event: str, fields: Mapping[str, object]) -> dict[str, object]:
    """Build a log record while redacting secret looking fields."""
    if not event.strip():
        raise ValueError("event is required")
    safe = {
        key: "[redacted]" if key.lower() in SECRET_KEYS else value
        for key, value in fields.items()
    }
    return {"event": event.strip(), "fields": safe}


def chaos_plan(service: str, failure: str, blast_radius: float) -> dict[str, object]:
    """Validate a small chaos experiment plan before it runs."""
    if not service.strip() or not failure.strip() or not 0 < blast_radius <= 0.1:
        raise ValueError("chaos plan is incomplete or blast radius is unsafe")
    return {"service": service, "failure": failure, "blast_radius": blast_radius, "approved": False}


def supply_chain_check(requirements: Sequence[str]) -> dict[str, object]:
    """Flag requirements that are not pinned to an exact version."""
    unpinned = [item for item in requirements if "==" not in item]
    return {"pinned": not unpinned, "unpinned": unpinned}


def browser_smoke_plan(base_url: str, paths: Sequence[str]) -> list[str]:
    """Build browser smoke URLs for an HTTPS base and safe paths."""
    if not base_url.startswith("https://") or not paths:
        raise ValueError("browser smoke inputs are invalid")
    urls = []
    for path in paths:
        if not path.startswith("/") or ".." in path:
            raise ValueError("browser smoke path is unsafe")
        urls.append(base_url.rstrip("/") + path)
    return urls
