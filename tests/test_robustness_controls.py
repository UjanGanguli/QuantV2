# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

import pytest

from quantv2.ui import robustness_controls as robust


def test_robustness_core():
    assert robust.overfitting_gap(2.0, 1.0)["warning"] is True
    assert robust.reality_adjustment(2.0, 20) < 2.0
    assert robust.plateau_score([0.8, 1.0]) == pytest.approx(0.8)
    assert robust.lag_sensitivity(1.0, 0.8) == pytest.approx(0.2)
    assert robust.excursion_stats([0.1, -0.2, 0.05])["max_drawdown"] < 0
    assert robust.sequence_risk([0.1, 0.1], 0.01) == pytest.approx(1.189)


def test_robustness_portfolio():
    assert robust.regime_breaks([1.0, 1.1, 2.0], 0.5) == [2]
    assert robust.factor_exposure([0.02, 0.04, 0.06], [0.01, 0.02, 0.03]) == pytest.approx(2.0)
    assert robust.holdings_overlap({"A": 0.6}, {"A": 0.4, "B": 0.6}) == pytest.approx(0.4)
    weights = robust.parity_weights({"A": 0.1, "B": 0.2})
    assert weights["A"] == pytest.approx(2 / 3)
    assert robust.stress_grid([0.5, 0.5], [[-0.1, 0.1]]) == [0.0]
    assert robust.tax_drag(0.1, 0.5, 0.2) == pytest.approx(0.09)


@pytest.mark.parametrize(
    "call",
    [
        lambda: robust.parity_weights({"A": 0.0}),
        lambda: robust.tax_drag(0.1, 1.0, 2.0),
        lambda: robust.lag_sensitivity(0.0, 1.0),
    ],
)
def test_robustness_rejects_unsafe(call):
    with pytest.raises(ValueError):
        call()
