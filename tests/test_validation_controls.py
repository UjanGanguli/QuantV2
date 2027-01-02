# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

import pytest

from quantv2.ui import validation_controls as validation


def test_purged_and_combinatorial_splits():
    train, test = validation.purged_split(20, 10, 3)
    assert train == list(range(10))
    assert test == list(range(13, 20))
    assert len(validation.combinatorial_splits(6, 2)) == 15


def test_reality_and_registry_penalize_trials():
    assert validation.reality_check(2.0, [0.5, 1.0, 2.5]) == pytest.approx(0.5)
    record = validation.trial_registry_record("demo", 1.5, 20)
    assert record["adjusted_sharpe"] < 1.5
    assert len(str(record["digest"])) == 64


def test_costs_tails_stress_and_active_share():
    assert validation.capacity_estimate(1000.0, 0.1) == 100.0
    assert validation.liquidity_adjusted_return(0.05, 0.01, 0.005) == pytest.approx(0.04)
    assert validation.tail_loss([-0.1, -0.05, 0.01, 0.02], 0.75) == pytest.approx(0.1)
    assert validation.stress_loss({"A": 0.6, "B": 0.4}, {"A": -0.1, "B": 0.05}) == pytest.approx(0.04)
    assert validation.borrow_adjusted_return(0.1, 0.365, 10, 0.5) == pytest.approx(0.095)
    assert validation.tax_adjusted_return(0.1, 0.2, 0.02) == pytest.approx(0.084)
    assert validation.active_share([0.7, 0.3], [0.5, 0.5]) == pytest.approx(0.2)


def test_intraday_validation_rejects_lookahead():
    assert validation.intraday_validation(75, 30, 0)["valid"] is True
    assert validation.intraday_validation(75, 30, 1)["valid"] is False


@pytest.mark.parametrize(
    "call",
    [
        lambda: validation.purged_split(10, 8, 5),
        lambda: validation.capacity_estimate(100.0, 0.5),
        lambda: validation.stress_loss({"A": 1.0}, {"B": -0.1}),
        lambda: validation.tax_adjusted_return(0.1, 1.5),
    ],
)
def test_validation_rejects_unsafe_inputs(call):
    with pytest.raises(ValueError):
        call()
