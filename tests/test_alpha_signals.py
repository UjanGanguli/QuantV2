# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

import math

import pytest

from quantv2.core import alpha_signals as alpha


def test_alpha_scores_are_bounded():
    scores = [
        alpha.residual_momentum([0.02, 0.01, 0.03, 0.02], [0.01, 0.0, 0.01, 0.0]),
        alpha.earnings_drift(0.8, 5),
        alpha.delivery_signal(0.7, 0.5),
        alpha.futures_basis(101.0, 100.0, 0.005),
        alpha.options_skew(0.2, 0.3),
        alpha.intraday_pairs([1.0, 1.1, 0.9, 1.4]),
        alpha.volatility_signal(0.15, 0.2),
        alpha.news_signal(0.5, 0.8, 2.0),
        alpha.crowding_signal(0.2, 0.1, 1.2),
        alpha.regime_signal(0.5, 0.2, 0.4),
        alpha.decay_adjusted_signal(0.9, 10.0, 20.0),
        alpha.event_signal(0.6, 0.5, 10),
    ]
    assert len(scores) == 12
    assert all(math.isfinite(score) and -1.0 <= score <= 1.0 for score in scores)


def test_alpha_direction_and_decay():
    assert alpha.earnings_drift(1.0, 0) > alpha.earnings_drift(1.0, 20)
    assert alpha.delivery_signal(0.8, 0.4) > 0
    assert alpha.options_skew(0.2, 0.4) > 0
    assert alpha.news_signal(-1.0, 1.0, 0.0) == -1.0


@pytest.mark.parametrize(
    "call",
    [
        lambda: alpha.delivery_signal(1.5, 0.5),
        lambda: alpha.futures_basis(0.0, 100.0, 0.0),
        lambda: alpha.news_signal(2.0, 0.5, 0.0),
        lambda: alpha.event_signal(0.5, 1.5, 0),
        lambda: alpha.residual_momentum([math.inf, 0.0, 0.0], [0.0, 0.1, 0.2]),
    ],
)
def test_alpha_rejects_unsafe_inputs(call):
    with pytest.raises(ValueError):
        call()
