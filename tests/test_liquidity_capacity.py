# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Offline tests for liquidity capacity limits based on traded value participation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantv2.core.liquidity_capacity import (
    apply_participation_cap,
    compute_rolling_median_traded_value,
    estimate_days_to_trade,
)
from quantv2.core.quant_engine import (
    BacktestConfig,
    compute_features,
    detect_regime,
    generate_signals,
    run_backtest,
    run_portfolio_backtest,
)
from tests.test_quant_engine import make_synthetic_ohlcv
from quantv2.ui.views.single_stock import build_run_summary_text


def test_rolling_median_traded_value_uses_only_prior_dates():
    dates = pd.bdate_range("2024-01-01", periods=5)
    df = pd.DataFrame(
        {
            "Open": [100.0] * 5,
            "High": [102.0] * 5,
            "Low": [98.0] * 5,
            "Close": [100.0, 100.0, 100.0, 100.0, 1000.0],
            "Volume": [1000.0, 1000.0, 1000.0, 1000.0, 999999.0],
        },
        index=dates,
    )
    med_tv = compute_rolling_median_traded_value(df, window=3)
    # Bar 0 has no prior bar -> 0.0
    assert med_tv.iloc[0] == 0.0
    # Bar 4 must NOT include bar 4's huge spike (1000 * 999999); it only sees bars 1..3
    assert med_tv.iloc[4] == 100_000.0


def test_thinly_traded_name_clips_while_liquid_fills_in_full():
    res = apply_participation_cap(
        target_orders={"LIQUID.NS": 500_000.0, "THIN.NS": 500_000.0},
        median_traded_values={"LIQUID.NS": 100_000_000.0, "THIN.NS": 1_000_000.0},
        participation_rate=0.10,  # 10% cap -> 10M for LIQUID, 100k for THIN
    )
    assert res["status"] == "capped"
    assert res["clipped_by_name"]["LIQUID.NS"] is False
    assert res["filled_orders"]["LIQUID.NS"] == 500_000.0

    assert res["clipped_by_name"]["THIN.NS"] is True
    assert res["filled_orders"]["THIN.NS"] == 100_000.0
    assert res["unfilled_remainder"]["THIN.NS"] == 400_000.0
    assert res["clipped_count"] == 1
    assert res["days_to_trade"]["THIN.NS"] == 5.0
    assert np.isclose(res["participation_by_name"]["THIN.NS"], 10.0)


def test_zero_participation_rate_blocks_new_orders_and_explains_why():
    res = apply_participation_cap(
        target_orders={"TCS.NS": 100_000.0},
        median_traded_values={"TCS.NS": 50_000_000.0},
        participation_rate=0.0,
    )
    assert res["status"] == "blocked"
    assert res["blocked"] is True
    assert "0%" in res["blocked_reason"]
    assert res["filled_orders"]["TCS.NS"] == 0.0

    df = make_synthetic_ohlcv(n_days=140, seed=42)
    feat = generate_signals(detect_regime(compute_features(df)))
    bt = run_backtest(
        feat,
        BacktestConfig(
            initial_capital=1_000_000.0,
            max_participation_rate=0.0,
            mc_exit_sims=20,
        ),
    )
    assert bt["liquidity_mode"] == "blocked"
    assert len([t for t in bt["trades"] if t["type"] == "BUY"]) == 0
    if bt["clipped_trade_count"] > 0:
        assert "0%" in bt["liquidity_blocked_reason"]


def test_uncapped_vs_capped_backtest_and_portfolio_capacity():
    df = make_synthetic_ohlcv(n_days=160, seed=11)
    # Make volume very thin so 1% participation clips orders
    df["Volume"] = 100.0
    feat = generate_signals(detect_regime(compute_features(df)))

    uncapped = run_backtest(feat, BacktestConfig(initial_capital=500_000.0, mc_exit_sims=20))
    capped = run_backtest(
        feat,
        BacktestConfig(initial_capital=500_000.0, max_participation_rate=0.01, mc_exit_sims=20),
    )
    assert uncapped["liquidity_mode"] == "uncapped"
    assert capped["liquidity_mode"] == "capped"
    assert capped["participation_rate"] == 0.01

    # Portfolio backtest with one thin and three liquid names
    universe = {}
    for idx, sym in enumerate(["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]):
        u_df = make_synthetic_ohlcv(n_days=220, seed=20 + idx)
        if sym == "HDFCBANK.NS":
            u_df["Volume"] = 50.0
        universe[sym] = u_df

    port_uncapped = run_portfolio_backtest(universe, top_n=3, initial_capital=1_000_000.0)
    port_capped = run_portfolio_backtest(
        universe, top_n=3, initial_capital=1_000_000.0, max_participation_rate=0.05
    )
    assert port_uncapped["liquidity_mode"] == "uncapped"
    assert port_capped["liquidity_mode"] == "capped"
    assert port_capped["clipped_trade_count"] >= 1


def test_estimate_days_and_exported_summary_include_capacity_fields():
    assert estimate_days_to_trade(250_000.0, 1_000_000.0, 0.05) == 5.0
    summary_uncapped = build_run_summary_text(
        "RELIANCE.NS",
        {"Total Return (%)": 10.0, "CAGR (%)": 8.0, "Sharpe Ratio": 1.1, "Max Drawdown (%)": -5.0},
        run_context={"participation_rate": None, "clipped_trade_count": 0},
    )
    assert "Liquidity Cap: Uncapped | Clipped Trades: 0" in summary_uncapped

    summary_capped = build_run_summary_text(
        "RELIANCE.NS",
        {"Total Return (%)": 10.0, "CAGR (%)": 8.0, "Sharpe Ratio": 1.1, "Max Drawdown (%)": -5.0},
        run_context={"participation_rate": 0.05, "clipped_trade_count": 3},
    )
    assert "Liquidity Cap: 5.0% | Clipped Trades: 3" in summary_capped
