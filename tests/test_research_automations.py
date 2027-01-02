# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

from datetime import date

import pytest

from quantv2.automations import research_automations as auto


def test_research_checks_pass_and_fail_closed():
    checks = [
        auto.golden_check({"a": 1}, {"a": 1}),
        auto.leakage_check(1.0, 2.0),
        auto.decay_check(5.0, 10.0),
        auto.overfitting_check(1.2, 1.0),
        auto.universe_check(["AAA", "BBB"], 2),
        auto.calendar_check(date(2026, 12, 24), set()),
        auto.provider_check("ok", 5.0, 15.0),
        auto.news_check(0.9, 1.0),
        auto.cost_check(0.05, [0.01, 0.01]),
        auto.capacity_check(100.0, 10000.0),
        auto.stress_check(0.05, 0.1),
        auto.visual_check(800, 400, "Chart"),
        auto.accessibility_check(5.0, ["Run"]),
    ]
    assert len(checks) == 13
    assert all(check["passed"] is True for check in checks)
    assert auto.leakage_check(2.0, 1.0)["passed"] is False
    assert len(str(auto.reproducibility_record(7, {"window": 20})["digest"])) == 64


@pytest.mark.parametrize(
    "call",
    [
        lambda: auto.capacity_check(100.0, 1000.0, 0.5),
        lambda: auto.news_check(2.0, 1.0),
        lambda: auto.cost_check(0.1, [-0.1]),
    ],
)
def test_research_automations_reject_unsafe(call):
    with pytest.raises(ValueError):
        call()
