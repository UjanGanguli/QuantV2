# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

from datetime import date

import pytest

from quantv2.ui import portfolio_controls as portfolio


def test_risk_and_allocation():
    assert portfolio.cvar([-0.1, -0.05, 0.01, 0.02], 0.75) == pytest.approx(0.1)
    weights = portfolio.hrp_weights({"A": 0.01, "B": 0.04, "C": 0.02}, {"A": "x", "B": "x", "C": "y"})
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["A"] > weights["B"]
    blended = portfolio.black_litterman([0.05, 0.03], [0.02, 0.08], 0.5)
    assert sum(blended) == pytest.approx(1.0)


def test_turnover_liquidity_tax_and_bands():
    assert portfolio.turnover([0.6, 0.4], [0.5, 0.5]) == pytest.approx(0.1)
    capped = portfolio.liquidity_capped_weights([0.8, 0.2], [0.5, 0.5])
    assert sum(capped) == pytest.approx(1.0)
    lots = [{"symbol": "AAA", "cost": 100.0, "value": 80.0}, {"symbol": "BBB", "cost": 50.0, "value": 60.0}]
    assert portfolio.tax_harvest_candidates(lots, 10.0) == ["AAA"]
    assert portfolio.rebalance_bands([0.6, 0.4], [0.5, 0.5], 0.05) == [True, True]


def test_execution_paper_gateway_margin_settlement():
    assert portfolio.execution_schedule(100.0, 4, 0.1) == [25.0, 25.0, 25.0, 25.0]
    assert portfolio.paper_guard("paper")["allowed"] is True
    assert portfolio.paper_guard("live")["allowed"] is False
    order = portfolio.gateway_order("aaa", 10.0, 100.0, "paper")
    assert order["sent"] is False
    assert portfolio.margin_estimate(1000.0, 0.2, 0.5) == pytest.approx(250.0)
    assert portfolio.settlement_date(date(2026, 12, 24), 1) == date(2026, 12, 25)


@pytest.mark.parametrize(
    "call",
    [
        lambda: portfolio.gateway_order("AAA", 1.0, 10.0, "live"),
        lambda: portfolio.execution_schedule(100.0, 4, 0.5),
        lambda: portfolio.hrp_weights({"A": 0.0}, {"A": "x"}),
        lambda: portfolio.margin_estimate(100.0, 1.5, 0.0),
    ],
)
def test_portfolio_rejects_unsafe_inputs(call):
    with pytest.raises(ValueError):
        call()
