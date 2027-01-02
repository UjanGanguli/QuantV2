# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Synthetic-portfolio tests for deterministic stress scenarios."""

import copy

import pytest

from quantv2.core.stress_scenarios import (
    HYPOTHETICAL_LABEL,
    SCENARIOS,
    StressScenario,
    apply_gap_shock,
    apply_gap_to_series,
    run_stress_scenario,
)


def test_gap_minus_20_exact_equity_change():
    # Fully invested known portfolio: 60k + 40k = 100k equity.
    result = run_stress_scenario(
        100_000.0,
        {"AAA": 60_000.0, "BBB": 40_000.0},
        StressScenario(name="gap -20%", gap_pct=-0.20),
    )
    assert result.stressed_equity == 80_000.0
    assert result.equity_change == -20_000.0
    assert result.equity_change_pct == pytest.approx(-0.20)
    assert result.drawdown_pct == pytest.approx(0.20)
    assert result.stressed_positions == {"AAA": 48_000.0, "BBB": 32_000.0}
    assert result.transaction_cost == 0.0


def test_gap_only_shocks_invested_part_not_cash():
    # 50k invested, 50k cash: a -20% gap costs exactly 10k.
    result = run_stress_scenario(
        100_000.0, {"AAA": 50_000.0}, StressScenario(name="gap", gap_pct=-0.20)
    )
    assert result.stressed_equity == 90_000.0


def test_shocks_are_pure_and_base_inputs_unchanged():
    positions = {"AAA": 60_000.0, "BBB": -10_000.0}
    original = copy.deepcopy(positions)
    series = [100_000.0, 101_000.0, 99_000.0]
    series_original = list(series)
    for scenario in SCENARIOS.values():
        result = run_stress_scenario(100_000.0, positions, scenario)
        assert positions == original
        assert result.base_positions == original
        assert result.base_positions is not positions
        assert result.stressed_positions is not positions
    assert apply_gap_shock(positions, -0.10) == {"AAA": 54_000.0, "BBB": -9_000.0}
    assert positions == original
    assert apply_gap_to_series(series, -0.20) == [80_000.0, 80_800.0, 79_200.0]
    assert series == series_original


def test_composition_order_gap_then_volatility_then_liquidity():
    # Gap first: 100k -> 80k position/equity. Volatility x2 halves the
    # position to 40k, so turnover is 40k (not 50k pre-gap). Liquidity
    # widens 5 bps to 20 bps on that turnover: cost = 40,000 * 0.002 = 80.
    result = run_stress_scenario(
        100_000.0,
        {"AAA": 100_000.0},
        StressScenario(
            name="combined",
            gap_pct=-0.20,
            volatility_multiplier=2.0,
            liquidity_multiplier=4.0,
            base_slippage_bps=5.0,
        ),
    )
    assert result.turnover == 40_000.0
    assert result.transaction_cost == pytest.approx(80.0)
    assert result.stressed_equity == pytest.approx(79_920.0)
    assert result.stressed_positions == {"AAA": 40_000.0}
    assert "gap, then volatility sizing, then liquidity cost" in result.assumptions[0]


def test_volatility_spike_rescales_sizing_and_charges_turnover():
    result = run_stress_scenario(
        100_000.0,
        {"AAA": 80_000.0, "BBB": 20_000.0},
        StressScenario(name="vol x2", volatility_multiplier=2.0, base_slippage_bps=0.0),
    )
    assert result.stressed_positions == {"AAA": 40_000.0, "BBB": 10_000.0}
    assert result.turnover == 50_000.0
    assert result.stressed_equity == 100_000.0


def test_liquidity_widening_charges_forced_exit_at_widened_spread():
    # Full exit of 100k at 5 bps x4 = 20 bps costs exactly 200.
    result = run_stress_scenario(
        100_000.0,
        {"AAA": 100_000.0},
        StressScenario(
            name="liquidity", liquidity_multiplier=4.0, forced_exit_fraction=1.0
        ),
    )
    assert result.transaction_cost == pytest.approx(200.0)
    assert result.stressed_equity == pytest.approx(99_800.0)
    assert result.stressed_positions == {"AAA": 0.0}


def test_risk_limit_breach_flags_forced_derisking():
    result = run_stress_scenario(
        100_000.0,
        {"AAA": 100_000.0},
        StressScenario(name="gap", gap_pct=-0.20, max_drawdown_limit=0.15),
    )
    assert result.forced_derisking is True
    assert result.risk_limit_breaches
    calm = run_stress_scenario(
        100_000.0,
        {"AAA": 100_000.0},
        StressScenario(name="gap", gap_pct=-0.10, max_drawdown_limit=0.15),
    )
    assert calm.forced_derisking is False


def test_results_labelled_hypothetical_with_assumptions():
    result = run_stress_scenario(100_000.0, {"AAA": 100_000.0}, SCENARIOS["Overnight gap -20%"])
    assert result.label == HYPOTHETICAL_LABEL
    assert any("not a prediction" in line for line in result.assumptions)
    assert any("-20.0%" in line for line in result.assumptions)
    rows = dict((name, (base, stressed)) for name, base, stressed in result.comparison_rows())
    assert rows["Equity"] == (100_000.0, 80_000.0)


def test_presets_cover_gap_volatility_and_liquidity():
    names = " ".join(SCENARIOS).lower()
    assert "gap -10%" in names
    assert "gap -20%" in names
    assert "volatility" in names
    assert "liquidity" in names


def test_invalid_scenario_inputs_rejected():
    with pytest.raises(ValueError):
        StressScenario(name="bad", gap_pct=-1.0)
    with pytest.raises(ValueError):
        StressScenario(name="bad", volatility_multiplier=0.0)
    with pytest.raises(ValueError):
        StressScenario(name="bad", forced_exit_fraction=1.5)
    with pytest.raises(ValueError):
        run_stress_scenario(float("nan"), {"AAA": 1.0}, StressScenario(name="x"))
