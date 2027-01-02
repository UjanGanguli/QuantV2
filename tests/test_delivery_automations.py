# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

import pytest

from quantv2.automations import delivery_automations as auto


def test_delivery_checks_pass_and_fail_closed():
    checks = [
        auto.journey_check(["open", "run"], ["open", "run"]),
        auto.profiler_check(50.0, 100.0),
        auto.format_check(["module.py", "guide.md"]),
        auto.media_check(1000, "Chart"),
        auto.workflow_check({"contents": "read"}, 10),
        auto.dependency_check(["pytest==8.0"]),
        auto.sbom_record([{"name": "pytest", "version": "8.0"}]),
        auto.deployment_check("staging", False, True),
        auto.ruleset_check(1, ["tests"]),
        auto.docs_check(["Summary", "Safety"], ["Summary", "Safety"]),
        auto.credit_check("Copyright notice", "MIT"),
        auto.claim_check("Faster", ["benchmark report"]),
        auto.release_check("v1.2.3", "Notes", True),
        auto.health_check({"tests": True, "docs": True}),
    ]
    assert len(checks) == 14
    assert all(check["passed"] is True for check in checks)
    assert auto.deployment_check("production", False, True)["passed"] is False
    assert auto.workflow_check({"contents": "write"}, 10)["passed"] is False


@pytest.mark.parametrize(
    "call", [lambda: auto.sbom_record([]), lambda: auto.health_check({}), lambda: auto.profiler_check(1.0, 0.0)]
)
def test_delivery_automations_reject_unsafe(call):
    with pytest.raises(ValueError):
        call()
