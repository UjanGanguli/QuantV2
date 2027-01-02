# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Unit tests for quant_engine core calculations, edge cases, and backtesting."""

import numpy as np
import pandas as pd
import pytest

from quantv2.core.quant_engine import (
    STOCK_SECTORS,
    STOCK_UNIVERSE,
    UNIVERSE_PRESETS,
    BacktestConfig,
    _score_wf_equity,
    apply_sector_cap,
    bootstrap_sharpe_ci,
    compute_factor_correlations,
    compute_features,
    compute_metrics,
    compute_position_size,
    compute_rolling_ic,
    compute_top_drawdowns,
    construct_portfolio_weights,
    cost_sensitivity_analysis,
    detect_regime,
    estimate_execution_cost,
    find_breakeven_cost,
    generate_signals,
    monte_carlo_cone,
    monte_carlo_exit_vectorized,
    normalize_nse_ticker,
    permutation_test_alpha,
    preprocess_universe,
    rank_universe_cross_sectional,
    run_backtest,
    run_long_short_backtest,
    run_portfolio_backtest,
    run_walk_forward,
)


def make_synthetic_ohlcv(
    n_days: int = 320,
    drift: float = 0.0005,
    vol: float = 0.015,
    start_price: float = 1000.0,
    seed: int = 123,
) -> pd.DataFrame:
    """Create deterministic synthetic daily OHLCV market data."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    log_rets = rng.normal(loc=drift, scale=vol, size=n_days)
    close = start_price * np.exp(np.cumsum(log_rets))
    open_p = close * np.exp(rng.normal(0.0, 0.003, size=n_days))
    high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.001, 0.012, size=n_days))
    low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.001, 0.012, size=n_days))
    volume = rng.integers(500_000, 3_000_000, size=n_days).astype(float)

    # Inject a couple of high-volume spikes so volume factor triggers in tests
    if n_days > 120:
        volume[120] *= 5.0
    if n_days > 220:
        volume[220] *= 6.0

    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


def test_normalize_nse_ticker():
    assert normalize_nse_ticker("  hcltech ") == "HCLTECH.NS"
    assert normalize_nse_ticker("tcs.ns") == "TCS.NS"
    assert normalize_nse_ticker("INFY.BO") == "INFY.BO"
    assert normalize_nse_ticker("   ") == ""


def test_feature_engineering_and_regime_detection():
    raw = make_synthetic_ohlcv(n_days=320)
    feats = compute_features(raw, ma_fast=20, ma_slow=50)

    expected_cols = {
        "returns",
        "ma_fast",
        "ma_slow",
        "ma_spread",
        "RSI",
        "volatility_20d",
        "volatility_60d",
        "vol_regime_ratio",
        "vol_z",
        "MACD",
        "MACD_signal",
        "MACD_hist",
        "BB_upper",
        "BB_lower",
        "BB_width",
        "BB_pctB",
        "ATR",
        "ATR_pct",
        "rolling_sharpe",
        "return_skew",
        "adv_20d",
    }
    assert expected_cols.issubset(set(feats.columns))
    assert not feats.isna().any().any()

    reg = detect_regime(feats)
    assert set(reg["trend_regime"].unique()).issubset({"bull", "bear", "neutral"})
    assert set(reg["vol_regime"].unique()).issubset({"low_vol", "normal", "high_vol"})
    conf = reg["regime_confidence"].dropna()
    assert len(conf) > 0
    assert (conf >= 0.0).all()
    assert (conf <= 1.0).all()


def test_generate_signals_respects_weights_and_gates():
    raw = make_synthetic_ohlcv(n_days=320, drift=0.0012)
    feats = detect_regime(compute_features(raw))

    sig_default = generate_signals(feats, 1.0, 1.0, 1.0, quality_filter=True, regime_aware=True)
    sig_zero = generate_signals(feats, 0.0, 0.0, 0.0, quality_filter=True, regime_aware=True)

    assert set(sig_default["signal"].unique()).issubset({0, 1})
    assert (sig_zero["composite_score"] == 0.0).all()
    assert (sig_zero["signal"] == 0).all()


def test_execution_cost_uses_actual_price_for_adv_value():
    # Higher share price -> larger ADV rupee value -> lower participation -> lower impact
    low_price_cost = estimate_execution_cost(
        trade_value=100_000.0,
        adv=1_000_000.0,
        atr_pct=2.0,
        base_slippage_bps=5,
        commission_bps=10,
        price=10.0,
    )
    high_price_cost = estimate_execution_cost(
        trade_value=100_000.0,
        adv=1_000_000.0,
        atr_pct=2.0,
        base_slippage_bps=5,
        commission_bps=10,
        price=2000.0,
    )
    assert low_price_cost > high_price_cost
    assert estimate_execution_cost(0.0, 1_000_000.0, 2.0, price=100.0) == 0.0


def test_position_sizing_bounds():
    shares = compute_position_size(
        capital=100_000.0,
        price=500.0,
        current_vol=0.20,
        target_vol=0.15,
        max_position_pct=0.8,
        signal_strength=1.0,
    )
    # 0.15 / 0.20 = 0.75 <= 0.80 -> 75,000 / 500 = 150 shares
    assert shares == pytest.approx(150.0)

    capped = compute_position_size(
        capital=100_000.0,
        price=500.0,
        current_vol=0.05,
        target_vol=0.15,
        max_position_pct=0.5,
        signal_strength=1.0,
    )
    assert capped == pytest.approx(100.0)
    assert compute_position_size(100_000.0, 500.0, 0.0) == 0.0


def test_backtest_is_deterministic_and_keeps_non_negative_equity():
    raw = make_synthetic_ohlcv(n_days=350, drift=0.001)
    df = generate_signals(detect_regime(compute_features(raw)))
    cfg = BacktestConfig(initial_capital=100_000.0, use_vol_sizing=False, random_seed=42)

    bt1 = run_backtest(df, cfg)
    bt2 = run_backtest(df, cfg)

    pd.testing.assert_series_equal(bt1["equity"], bt2["equity"])
    assert bt1["trades"] == bt2["trades"]
    assert (bt1["equity"] > 0).all()


def test_monte_carlo_functions_deterministic_with_seed():
    rets = np.linspace(-0.02, 0.025, 60)
    e1 = monte_carlo_exit_vectorized(rets, horizon=5, n_sims=200, seed=7)
    e2 = monte_carlo_exit_vectorized(rets, horizon=5, n_sims=200, seed=7)
    assert e1 == e2

    c1 = monte_carlo_cone(rets, last_price=1000.0, horizon=20, n_sims=200, seed=7)
    c2 = monte_carlo_cone(rets, last_price=1000.0, horizon=20, n_sims=200, seed=7)
    np.testing.assert_array_equal(c1["p50"], c2["p50"])
    assert np.all(c1["p5"] <= c1["p50"])
    assert np.all(c1["p50"] <= c1["p95"])


def test_metrics_aligned_alpha_and_significance_tests():
    dates = pd.bdate_range("2024-01-01", periods=100)
    strat_eq = pd.Series(100_000.0 * np.exp(np.linspace(0.0, 0.25, 100)), index=dates)
    # Benchmark spans a longer range; alpha should align on common dates cleanly
    bench_dates = pd.bdate_range("2023-06-01", periods=250)
    bench_rets = pd.Series(0.0005, index=bench_dates)

    metrics = compute_metrics(strat_eq, initial_capital=100_000.0, benchmark_returns=bench_rets)
    assert "Sharpe Ratio" in metrics
    assert "Alpha (ann.)" in metrics
    assert "Beta" in metrics
    assert metrics["Max Drawdown Days"] == 0

    # Verify drawdown duration on a series with an underwater dip and recovery
    dip_eq = pd.Series([100.0, 110.0, 99.0, 95.0, 105.0, 112.0, 110.0, 115.0], index=dates[:8])
    dip_m = compute_metrics(dip_eq)
    assert dip_m["Max Drawdown Days"] == 3
    assert dip_m["Avg Drawdown Days"] == 2.0
    assert len(UNIVERSE_PRESETS["All 20 NSE Large-Cap"]) == 20

    strat_rets = strat_eq.pct_change().dropna()
    boot = bootstrap_sharpe_ci(strat_rets, n_bootstrap=300, block_size=5, risk_free_rate=0.065, n_trials=3, seed=42)
    assert boot["ci_low"] <= boot["sharpe_median"] <= boot["ci_high"]
    assert "deflated_p_value" in boot
    assert 0.0 <= boot["deflated_p_value"] <= 1.0

    # Higher risk-free rate should lower Sharpe ratio
    m_rf0 = compute_metrics(strat_eq, initial_capital=100_000.0, risk_free_rate=0.0)
    m_rf7 = compute_metrics(strat_eq, initial_capital=100_000.0, risk_free_rate=0.07)
    assert m_rf7["Sharpe Ratio"] < m_rf0["Sharpe Ratio"]

    perm = permutation_test_alpha(strat_rets, bench_rets, n_perms=300, seed=42)
    assert 0.0 <= perm["p_value"] <= 1.0


def test_cost_sensitivity_and_breakeven_edge_cases():
    assert find_breakeven_cost(pd.DataFrame()) == 0.0

    raw = make_synthetic_ohlcv(n_days=320, drift=0.001)
    df = generate_signals(detect_regime(compute_features(raw)))
    cfg = BacktestConfig(initial_capital=100_000.0, mc_exit_sims=100, random_seed=42)
    sens = cost_sensitivity_analysis(df, cfg, cost_range_bps=[0, 25, 100])
    assert len(sens) == 3
    be = find_breakeven_cost(sens)
    assert be >= 0.0


def test_walk_forward_and_factor_correlations():
    raw = make_synthetic_ohlcv(n_days=800, drift=0.0008)
    df = generate_signals(detect_regime(compute_features(raw)))
    cfg = BacktestConfig(initial_capital=100_000.0, lookback=40, mc_exit_sims=100, random_seed=42)

    wf = run_walk_forward(df, cfg, n_folds=3)
    assert "folds" in wf
    assert len(wf["folds"]) >= 1
    assert "best_mc_thresh" in wf["folds"][0]
    assert "best_rsi_exit" in wf["folds"][0]

    # Shorter 1.5y series should still produce walk-forward folds cleanly
    short_raw = make_synthetic_ohlcv(n_days=350, drift=0.0008)
    short_df = generate_signals(detect_regime(compute_features(short_raw)))
    short_wf = run_walk_forward(short_df, cfg, n_folds=3)
    assert len(short_wf["folds"]) >= 1

    corr = compute_factor_correlations(df)
    assert corr["static"].shape == (3, 3)
    assert len(corr["rolling"]) == 3


def test_walk_forward_expanding_window_grows_monotonically():
    raw = make_synthetic_ohlcv(n_days=600, drift=0.0006, seed=123)
    df = generate_signals(detect_regime(compute_features(raw)))
    cfg = BacktestConfig(initial_capital=100_000.0, lookback=40, mc_exit_sims=50, random_seed=42)
    params = {"exit_mc_threshold": [1.00, 1.01], "rsi_exit": [70]}

    wf_default = run_walk_forward(df, cfg, n_folds=4, train_pct=0.7, params_to_test=params)
    wf_rolling = run_walk_forward(df, cfg, n_folds=4, train_pct=0.7, params_to_test=params, window_mode="rolling")
    wf_expanding = run_walk_forward(
        df, cfg, n_folds=4, train_pct=0.7, params_to_test=params, window_mode="expanding"
    )

    assert wf_default["window_mode"] == "rolling"
    assert wf_default["folds"] == wf_rolling["folds"]
    assert wf_expanding["window_mode"] == "expanding"
    assert len(wf_expanding["folds"]) >= 3
    assert len(wf_expanding["folds"]) == len(wf_rolling["folds"])

    train_starts = [f["train_start"] for f in wf_expanding["folds"]]
    assert len(set(train_starts)) == 1
    assert train_starts[0] == df.index[0].strftime("%Y-%m-%d")

    train_lengths = [
        len(df.loc[f["train_start"] : f["train_end"]]) for f in wf_expanding["folds"]
    ]
    assert all(earlier < later for earlier, later in zip(train_lengths, train_lengths[1:]))

    for exp_fold, roll_fold in zip(wf_expanding["folds"], wf_rolling["folds"]):
        assert exp_fold["train_end"] < exp_fold["test_start"]
        assert exp_fold["test_start"] == roll_fold["test_start"]
        assert exp_fold["test_end"] == roll_fold["test_end"]

    with pytest.raises(ValueError, match="window_mode"):
        run_walk_forward(df, cfg, n_folds=3, window_mode="sliding")


def test_cross_sectional_pipeline():
    tickers = list(STOCK_UNIVERSE.keys())[:8]
    universe = {
        t: make_synthetic_ohlcv(n_days=260, drift=0.0003 * (idx - 3), seed=100 + idx) for idx, t in enumerate(tickers)
    }

    preprocessed = preprocess_universe(universe, min_bars=60)
    rank_df = rank_universe_cross_sectional(
        universe,
        top_n=3,
        ma_fast=20,
        ma_slow=50,
        weights=(1.0, 1.0, 1.0),
        quality_filter=True,
        regime_aware=True,
        standardize_cross_sectional=True,
        preprocessed_universe=preprocessed,
    )
    assert len(rank_df) == len(tickers)
    assert rank_df["rank"].tolist() == list(range(1, len(tickers) + 1))
    assert "cs_score" in rank_df.columns
    assert rank_df["signal_strength"].nunique() > 1

    for method in ("equal_weight", "inverse_vol", "signal_weighted", "min_variance", "risk_parity"):
        weights = construct_portfolio_weights(rank_df, universe, method=method, top_n=3)
        assert len(weights) == 3
        assert sum(weights.values()) == pytest.approx(1.0)
        assert all(w >= 0.0 for w in weights.values())

    ic = compute_rolling_ic(universe, forward_days=[5, 10], rolling_window=20)
    assert "5d" in ic and "10d" in ic
    assert "t_stat_naive" in ic["5d"]

    for m in ("equal_weight", "inverse_vol", "signal_weighted"):
        p_bt = run_portfolio_backtest(universe, top_n=3, method=m, rebalance_freq=20)
        assert "equity" in p_bt
        assert p_bt["n_rebalances"] >= 1

    ls = run_long_short_backtest(universe, top_n=3, bottom_n=3, rebalance_freq=20)
    assert "ls_equity" in ls
    assert ls["n_rebalances"] >= 1
    assert ls["total_cost_drag_pct"] >= 0.0


def test_compute_metrics_and_drawdowns_edge_cases():
    assert compute_metrics(pd.Series([100000.0])) == {}
    assert compute_metrics(pd.Series(dtype=float)) == {}
    assert len(compute_top_drawdowns(pd.Series([100000.0]))) == 0
    assert len(compute_top_drawdowns(pd.Series(dtype=float))) == 0

    flat_equity = pd.Series([100000.0] * 50, index=pd.bdate_range("2023-01-02", periods=50))
    metrics = compute_metrics(flat_equity)
    assert metrics["Sharpe Ratio"] == 0.0
    assert metrics["Sortino Ratio"] == 0.0
    assert metrics["Calmar Ratio"] == 0.0
    assert metrics["Total Return (%)"] == 0.0


@pytest.mark.parametrize(
    "tail",
    [[0.0] * 5, [-5_000.0] * 5, [0.0, 50_000.0, 60_000.0, 55_000.0, 58_000.0], [1e-9] * 5],
    ids=["zero", "below_zero", "zero_then_recovery", "near_zero"],
)
def test_metrics_on_total_loss_are_finite(tail):
    equity = pd.Series(list(np.linspace(100_000.0, 20_000.0, 300)) + tail)
    metrics = compute_metrics(equity)

    assert all(np.isfinite(value) for value in metrics.values()), metrics
    assert metrics["Max Drawdown (%)"] == -100.0
    assert -100.0 <= metrics["CAGR (%)"] < 0.0
    assert metrics["Calmar Ratio"] == pytest.approx(metrics["CAGR (%)"] / 100.0, abs=0.01)


def test_metrics_need_positive_starting_equity():
    assert compute_metrics(pd.Series([0.0, 100.0, 110.0, 120.0])) == {}


@pytest.mark.parametrize("objective", ["sharpe", "calmar", "total_return"])
def test_walk_forward_scores_depleted_equity_as_worst(objective):
    falling = list(np.linspace(100_000.0, 20_000.0, 300))
    assert _score_wf_equity(pd.Series(falling + [0.0, 50_000.0]), objective) == -999.0
    assert _score_wf_equity(pd.Series(falling + [-5_000.0]), objective) == -999.0
    assert _score_wf_equity(pd.Series(falling), objective) > -999.0


def test_run_walk_forward_zero_trade_fallback():
    raw = make_synthetic_ohlcv(n_days=100, drift=0.0, vol=0.0)
    df = generate_signals(detect_regime(compute_features(raw)))
    config = BacktestConfig()
    wf_res = run_walk_forward(df, config, n_folds=2, train_pct=0.5)
    assert "folds" in wf_res


def test_nse_statutory_costs_and_stop_exits_and_t_plus_1():
    base_cost = estimate_execution_cost(100_000.0, adv=1_000_000.0, atr_pct=1.5, price=500.0)
    nse_buy = estimate_execution_cost(
        100_000.0,
        adv=1_000_000.0,
        atr_pct=1.5,
        price=500.0,
        include_nse_charges=True,
        side="BUY",
    )
    nse_sell = estimate_execution_cost(
        100_000.0,
        adv=1_000_000.0,
        atr_pct=1.5,
        price=500.0,
        include_nse_charges=True,
        side="SELL",
    )
    assert nse_buy > nse_sell > base_cost

    # Construct sharp drop after entry to verify ATR stop-loss triggers at t+1
    raw = make_synthetic_ohlcv(n_days=250, drift=0.002, seed=42)
    df = generate_signals(detect_regime(compute_features(raw)))
    df.iloc[65, df.columns.get_loc("signal")] = 1
    # Crash close after entry
    df.iloc[68:, df.columns.get_loc("Close")] *= 0.70
    df.iloc[68:, df.columns.get_loc("Open")] *= 0.70

    cfg = BacktestConfig(
        initial_capital=100_000.0,
        use_vol_sizing=False,
        execution_timing="next_open",
        atr_stop_mult=1.5,
        mc_exit_sims=50,
        random_seed=42,
    )
    bt = run_backtest(df, cfg)
    sells = [t for t in bt["trades"] if t["type"] == "SELL"]
    assert len(sells) >= 1
    assert any(t["reason"] in {"ATR_STOP", "MONTE_CARLO", "RSI"} for t in sells)

    # Max hold days test
    cfg_hold = BacktestConfig(
        initial_capital=100_000.0,
        use_vol_sizing=False,
        execution_timing="next_open",
        atr_stop_mult=None,
        max_hold_days=5,
        exit_mc_threshold=0.0,
        rsi_exit=100.0,
        mc_exit_sims=50,
        random_seed=42,
    )
    bt_hold = run_backtest(df, cfg_hold)
    hold_sells = [t for t in bt_hold["trades"] if t["type"] == "SELL"]
    assert any(t["reason"] == "MAX_HOLD" for t in hold_sells)


def test_sector_caps_rank_buffer_and_min_hold_days():
    # HDFCBANK, ICICIBANK, SBIN are all Financials -> 3/4 weight in Financials before cap
    raw_w = {"HDFCBANK.NS": 0.4, "ICICIBANK.NS": 0.3, "SBIN.NS": 0.2, "TCS.NS": 0.1}
    capped = apply_sector_cap(raw_w, max_sector_weight=0.5)
    assert sum(capped.values()) == pytest.approx(1.0)
    fin_weight = sum(v for k, v in capped.items() if STOCK_SECTORS[k] == "Financials")
    assert fin_weight <= 0.5001

    tickers = list(STOCK_UNIVERSE.keys())[:10]
    universe = {
        t: make_synthetic_ohlcv(n_days=260, drift=0.0002 * (idx - 4), seed=200 + idx) for idx, t in enumerate(tickers)
    }
    ls_no_buf = run_long_short_backtest(universe, top_n=3, bottom_n=3, rebalance_freq=15, rank_buffer=0)
    ls_buf = run_long_short_backtest(universe, top_n=3, bottom_n=3, rebalance_freq=15, rank_buffer=3)
    assert ls_buf["avg_turnover_pct"] <= ls_no_buf["avg_turnover_pct"] + 0.1

    raw = make_synthetic_ohlcv(n_days=250, drift=0.001, seed=55)
    df = generate_signals(detect_regime(compute_features(raw)))
    cfg = BacktestConfig(initial_capital=100_000.0, min_hold_days=5, atr_stop_mult=None, mc_exit_sims=50)
    bt = run_backtest(df, cfg)
    sells = [t for t in bt["trades"] if t["type"] == "SELL" and t["reason"] in {"MONTE_CARLO", "RSI"}]
    assert all(t["hold_days"] >= 5 for t in sells)


def test_wilder_rsi_integer_shares_and_intraday_low_stop():
    raw = make_synthetic_ohlcv(n_days=260, drift=0.001, seed=77)
    wilder = compute_features(raw, use_wilder_rsi=True)
    sma = compute_features(raw, use_wilder_rsi=False)
    assert not np.allclose(wilder["RSI"].values, sma["RSI"].values)

    shares_int = compute_position_size(
        capital=100_000.0,
        price=333.0,
        current_vol=0.20,
        target_vol=0.15,
        max_position_pct=1.0,
        signal_strength=1.0,
        integer_shares=True,
    )
    assert shares_int == float(int(shares_int))

    # Trigger entry then intraday Low spike below ATR stop while Close stays high
    df = generate_signals(detect_regime(wilder))
    df.iloc[65, df.columns.get_loc("signal")] = 1
    df.iloc[68, df.columns.get_loc("Low")] *= 0.65
    cfg = BacktestConfig(
        initial_capital=100_000.0,
        use_vol_sizing=False,
        integer_shares=True,
        execution_timing="next_open",
        check_intraday_stops=True,
        atr_stop_mult=1.5,
        mc_exit_sims=50,
    )
    bt = run_backtest(df, cfg)
    buys = [t for t in bt["trades"] if t["type"] == "BUY"]
    sells = [t for t in bt["trades"] if t["type"] == "SELL"]
    assert all(t["shares"] == float(int(t["shares"])) for t in buys)
    assert any(t["reason"] == "ATR_STOP" for t in sells)


def test_var_cvar_metrics_and_portfolio_vol_targeting_and_wilder_universe():
    rng = np.random.default_rng(11)
    rets = pd.Series(rng.normal(0.0005, 0.02, 300), index=pd.bdate_range("2023-01-02", periods=300))
    eq = 100_000.0 * (1.0 + rets).cumprod()
    m = compute_metrics(eq, initial_capital=100_000.0)
    assert "VaR (95%) (%)" in m
    assert "CVaR (95%) (%)" in m
    assert m["CVaR (95%) (%)"] <= m["VaR (95%) (%)"] < 0.0

    tickers = list(STOCK_UNIVERSE.keys())[:6]
    universe = {
        t: make_synthetic_ohlcv(n_days=260, drift=0.0004, vol=0.028, seed=300 + idx) for idx, t in enumerate(tickers)
    }

    p_wilder = preprocess_universe(universe, min_bars=60, use_wilder_rsi=True)
    p_sma = preprocess_universe(universe, min_bars=60, use_wilder_rsi=False)
    sample_t = tickers[0]
    assert not np.allclose(p_wilder[sample_t]["RSI"].values, p_sma[sample_t]["RSI"].values)

    bt_unscaled = run_portfolio_backtest(
        universe,
        top_n=3,
        method="equal_weight",
        rebalance_freq=20,
        preprocessed_universe=p_wilder,
        target_vol=None,
        regime_scale=False,
    )
    bt_targeted = run_portfolio_backtest(
        universe,
        top_n=3,
        method="equal_weight",
        rebalance_freq=20,
        preprocessed_universe=p_wilder,
        target_vol=0.10,
        max_leverage=1.0,
        regime_scale=True,
    )
    assert bt_targeted["avg_exposure_pct"] < bt_unscaled["avg_exposure_pct"]
    assert bt_targeted["metrics"]["Ann. Volatility (%)"] <= bt_unscaled["metrics"]["Ann. Volatility (%)"]
    assert all("exposure_pct" in row for row in bt_targeted["rebalance_log"])


def test_portfolio_rank_hysteresis_and_walk_forward_min_trades():
    tickers = list(STOCK_UNIVERSE.keys())[:8]
    universe = {
        t: make_synthetic_ohlcv(n_days=260, drift=0.0002 * (idx - 3), seed=500 + idx) for idx, t in enumerate(tickers)
    }
    bt_no_buf = run_portfolio_backtest(universe, top_n=3, method="equal_weight", rebalance_freq=15, rank_buffer=0)
    bt_buf = run_portfolio_backtest(universe, top_n=3, method="equal_weight", rebalance_freq=15, rank_buffer=3)
    assert "avg_turnover_pct" in bt_no_buf and "avg_turnover_pct" in bt_buf
    assert bt_buf["avg_turnover_pct"] <= bt_no_buf["avg_turnover_pct"] + 0.1

    raw = make_synthetic_ohlcv(n_days=420, drift=0.0008, seed=91)
    sig_df = generate_signals(detect_regime(compute_features(raw)))
    cfg = BacktestConfig(initial_capital=100_000.0, mc_exit_sims=50, random_seed=42)
    wf_guarded = run_walk_forward(sig_df, cfg, n_folds=3, min_trades=2)
    wf_fallback = run_walk_forward(sig_df, cfg, n_folds=3, min_trades=999)
    assert len(wf_guarded["folds"]) >= 1
    assert len(wf_fallback["folds"]) == len(wf_guarded["folds"])


def test_long_short_backtest_returns_full_risk_metrics():
    tickers = list(STOCK_UNIVERSE.keys())[:8]
    universe = {
        t: make_synthetic_ohlcv(n_days=260, drift=0.0003 * (idx - 3), seed=610 + idx) for idx, t in enumerate(tickers)
    }
    ls = run_long_short_backtest(universe, top_n=3, bottom_n=3, rebalance_freq=20)
    assert "metrics" in ls
    ls_metrics = ls["metrics"]
    for expected_key in (
        "Sortino Ratio",
        "Calmar Ratio",
        "VaR (95%) (%)",
        "CVaR (95%) (%)",
        "Max Drawdown Days",
    ):
        assert expected_key in ls_metrics
    assert ls_metrics["CVaR (95%) (%)"] <= ls_metrics["VaR (95%) (%)"]


def test_top_drawdowns_wf_objectives_and_portfolio_next_open_nse():
    dates = pd.bdate_range("2023-01-02", periods=6)
    equity = pd.Series([100.0, 120.0, 90.0, 130.0, 117.0, 125.0], index=dates)
    dd_table = compute_top_drawdowns(equity, top_k=5)
    assert list(dd_table.columns) == [
        "Peak Date",
        "Trough Date",
        "Recovery Date",
        "Depth (%)",
        "Duration (bars)",
    ]
    assert len(dd_table) == 2
    assert dd_table.iloc[0]["Depth (%)"] == pytest.approx(-25.0, abs=1e-4)
    assert dd_table.iloc[0]["Recovery Date"] != "Ongoing"
    assert dd_table.iloc[1]["Depth (%)"] == pytest.approx(-10.0, abs=1e-4)
    assert dd_table.iloc[1]["Recovery Date"] == "Ongoing"

    raw = make_synthetic_ohlcv(n_days=450, drift=0.0005, seed=777)
    df = generate_signals(detect_regime(compute_features(raw)))
    cfg = BacktestConfig()
    for obj in ("sharpe", "calmar", "total_return"):
        wf = run_walk_forward(
            df,
            cfg,
            n_folds=3,
            train_pct=0.6,
            params_to_test={"exit_mc_threshold": [1.00, 1.01], "rsi_exit": [70]},
            min_trades=0,
            objective=obj,
        )
        assert len(wf["folds"]) >= 1
        assert len(wf["oos_equities"]) >= 1
        assert "avg_oos_sharpe" in wf

    tickers = list(STOCK_UNIVERSE.keys())[:5]
    universe = {
        t: make_synthetic_ohlcv(n_days=220, drift=0.0003 * (idx + 1), seed=810 + idx) for idx, t in enumerate(tickers)
    }
    bt_close = run_portfolio_backtest(
        universe,
        method="equal_weight",
        rebalance_freq=20,
        execution_timing="close",
        include_nse_charges=False,
    )
    bt_close_nse = run_portfolio_backtest(
        universe,
        method="equal_weight",
        rebalance_freq=20,
        execution_timing="close",
        include_nse_charges=True,
    )
    bt_open_nse = run_portfolio_backtest(
        universe,
        method="equal_weight",
        rebalance_freq=20,
        execution_timing="next_open",
        include_nse_charges=True,
    )
    assert not bt_open_nse["equity"].empty
    assert "Max Drawdown (%)" in bt_open_nse["metrics"]
    assert float(bt_close_nse["equity"].iloc[-1]) < float(bt_close["equity"].iloc[-1])
    assert not bt_open_nse["equity"].equals(bt_close_nse["equity"])


@pytest.fixture
def empty_price_history() -> pd.DataFrame:
    """Return an empty OHLCV price history DataFrame with standard columns."""
    return pd.DataFrame(
        {
            "Open": pd.Series(dtype=float),
            "High": pd.Series(dtype=float),
            "Low": pd.Series(dtype=float),
            "Close": pd.Series(dtype=float),
            "Volume": pd.Series(dtype=float),
        },
        index=pd.DatetimeIndex([], name="Date"),
    )


def test_empty_price_history_produces_empty_features_and_metrics(empty_price_history):
    featured = compute_features(empty_price_history)
    assert featured.empty
    assert "RSI" in featured.columns

    metrics = compute_metrics(empty_price_history["Close"])
    assert metrics == {}

    drawdowns = compute_top_drawdowns(empty_price_history["Close"])
    assert drawdowns.empty


def test_preprocess_universe_skips_empty_price_history_and_keeps_valid_stocks(empty_price_history):
    valid_df = make_synthetic_ohlcv(n_days=140, seed=101)
    processed = preprocess_universe(
        {"EMPTY.NS": empty_price_history, "RELIANCE.NS": valid_df},
        min_bars=60,
    )
    assert "EMPTY.NS" not in processed
    assert "RELIANCE.NS" in processed
    assert not processed["RELIANCE.NS"].empty
