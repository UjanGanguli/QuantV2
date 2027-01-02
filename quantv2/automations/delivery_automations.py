# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Delivery automation checks for releases and repository health."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence


def journey_check(steps: Sequence[str], completed: Sequence[str]) -> dict[str, object]:
    missing = [step for step in steps if step not in completed]
    return {"passed": not missing, "missing": missing}


def profiler_check(duration_ms: float, budget_ms: float) -> dict[str, object]:
    if duration_ms < 0 or budget_ms <= 0:
        raise ValueError("profiler inputs are invalid")
    return {"passed": duration_ms <= budget_ms, "headroom_ms": budget_ms - duration_ms}


def format_check(paths: Sequence[str]) -> dict[str, object]:
    bad = [path for path in paths if path.endswith((".py", ".md", ".yml")) and " " in path]
    return {"passed": not bad, "bad_paths": bad}


def media_check(size_bytes: int, alt_text: str, limit_bytes: int = 2000000) -> dict[str, object]:
    if size_bytes < 0 or limit_bytes <= 0:
        raise ValueError("media size is invalid")
    return {"passed": size_bytes <= limit_bytes and bool(alt_text.strip())}


def workflow_check(permissions: Mapping[str, str], timeout_minutes: int) -> dict[str, object]:
    safe = all(value in {"read", "none"} for value in permissions.values())
    return {"passed": safe and 0 < timeout_minutes <= 30}


def dependency_check(requirements: Sequence[str]) -> dict[str, object]:
    unpinned = [item for item in requirements if "==" not in item]
    return {"passed": not unpinned, "unpinned": unpinned}


def sbom_record(components: Sequence[Mapping[str, str]]) -> dict[str, object]:
    if not components or any(not item.get("name") or not item.get("version") for item in components):
        raise ValueError("SBOM components need name and version")
    payload = {"components": [dict(item) for item in components]}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {**payload, "digest": digest, "passed": True}


def deployment_check(environment: str, approved: bool, tests_passed: bool) -> dict[str, object]:
    env = environment.strip().lower()
    passed = tests_passed and (env != "production" or approved)
    return {"passed": passed, "environment": env}


def ruleset_check(required_reviews: int, required_checks: Sequence[str]) -> dict[str, object]:
    passed = required_reviews >= 1 and bool(required_checks)
    return {"passed": passed, "required_reviews": required_reviews}


def docs_check(headings: Sequence[str], required: Sequence[str]) -> dict[str, object]:
    missing = [heading for heading in required if heading not in headings]
    return {"passed": not missing, "missing": missing}


def credit_check(notice: str, license_name: str) -> dict[str, object]:
    passed = bool(notice.strip()) and bool(license_name.strip())
    return {"passed": passed, "license": license_name.strip()}


def claim_check(claim: str, evidence: Sequence[str]) -> dict[str, object]:
    passed = bool(claim.strip()) and bool(evidence) and all(item.strip() for item in evidence)
    return {"passed": passed, "evidence_count": len(evidence)}


def release_check(version: str, changelog: str, tests_passed: bool) -> dict[str, object]:
    valid_version = bool(re.fullmatch(r"v?[0-9]+\.[0-9]+\.[0-9]+", version))
    return {"passed": valid_version and bool(changelog.strip()) and tests_passed}


def health_check(checks: Mapping[str, bool]) -> dict[str, object]:
    if not checks:
        raise ValueError("health checks cannot be empty")
    failed = [name for name, passed in checks.items() if not passed]
    return {"passed": not failed, "failed": failed, "score": 1.0 - len(failed) / len(checks)}
