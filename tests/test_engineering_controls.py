# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

import pytest

from quantv2.ui import engineering_controls as engineering


def test_packages_models_property_golden_mutation():
    assert engineering.package_metadata("quant_v2", "1.2.3", "MIT")["version"] == "1.2.3"
    assert len(str(engineering.model_record("alpha", "v1", {"sharpe": 1.0})["digest"])) == 64
    assert engineering.property_check([0.1, 0.5], 0.0, 1.0) is True
    assert engineering.golden_compare({"a": 1}, {"a": 1})["matched"] is True
    assert engineering.mutation_score(8, 10) == 0.8


def test_performance_jobs_api_observability():
    assert engineering.performance_budget(50.0, 100.0)["within_budget"] is True
    assert engineering.job_retry_plan(3, 2.0) == [2.0, 4.0, 8.0]
    assert engineering.api_envelope({"ok": True}, "req1")["request_id"] == "req1"
    record = engineering.observability_record("login", {"token": "abc", "user": "demo"})
    assert record["fields"]["token"] == "[redacted]"


def test_chaos_supply_browser():
    assert engineering.chaos_plan("api", "latency", 0.05)["approved"] is False
    assert engineering.supply_chain_check(["pytest==8.0", "ruff"])["unpinned"] == ["ruff"]
    assert engineering.browser_smoke_plan("https://example.com", ["/health"]) == ["https://example.com/health"]


@pytest.mark.parametrize(
    "call",
    [
        lambda: engineering.chaos_plan("api", "outage", 0.5),
        lambda: engineering.browser_smoke_plan("http://example.com", ["/"]),
        lambda: engineering.job_retry_plan(9, 1.0),
        lambda: engineering.package_metadata("Bad", "1.0", "MIT"),
    ],
)
def test_engineering_rejects_unsafe_inputs(call):
    with pytest.raises(ValueError):
        call()
