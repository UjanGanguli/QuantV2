# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

import pytest

from quantv2.ui import product_controls as product


def test_comparison_explainability_scenario_alerts():
    rows = product.comparison_table({"B": {"sharpe": 1.0}, "A": {"sharpe": 1.2}})
    assert [row["name"] for row in rows] == ["A", "B"]
    ranked = product.explainability({"value": 0.3, "quality": -0.6})
    assert ranked[0]["feature"] == "quality"
    assert product.scenario_value(100.0, [-0.1, 0.1]) == [90.0, 110.00000000000001]
    assert product.alert_status(5.0, 0.0, 1.0)["state"] == "high"


def test_benchmark_tearsheet_journal_palette_mobile():
    excess = product.benchmark_excess([0.02, 0.01], [0.01, 0.01])
    assert excess["hit_rate"] == 0.5
    sheet = product.tearsheet([0.1, -0.05, 0.02])
    assert sheet["max_drawdown"] < 0
    assert product.journal_entry("Idea", "Thesis", "Risk")["title"] == "Idea"
    assert product.palette_search(["Open chart", "Export"], "chart") == ["Open chart"]
    assert len(product.mobile_summary("word " * 40, 40)) <= 43


def test_sandbox_uncertainty_provenance():
    assert product.sandbox_guard("simulate", "sandbox")["allowed"] is True
    assert product.sandbox_guard("trade", "sandbox")["allowed"] is False
    low, high = product.uncertainty_interval(10.0, 1.0, 2.0)
    assert (low, high) == (8.0, 12.0)
    record = product.provenance_record("prices", "v1", {"window": 20})
    assert len(str(record["digest"])) == 64


@pytest.mark.parametrize(
    "call",
    [
        lambda: product.journal_entry("", "Thesis", "Risk"),
        lambda: product.uncertainty_interval(1.0, -1.0),
        lambda: product.benchmark_excess([0.1], [0.1, 0.2]),
        lambda: product.alert_status(1.0, 2.0, 1.0),
    ],
)
def test_product_rejects_unsafe_inputs(call):
    with pytest.raises(ValueError):
        call()
