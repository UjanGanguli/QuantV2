"""Tests for Streamlit UI helpers, Plotly chart builders, and mocked yfinance data layer."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

if "yfinance" not in sys.modules:
    sys.modules["yfinance"] = MagicMock()

import app
from quant_engine import (
    BacktestConfig,
    bootstrap_sharpe_ci,
    compute_factor_correlations,
    compute_features,
    compute_rolling_ic,
    cost_sensitivity_analysis,
    detect_regime,
    find_breakeven_cost,
    generate_signals,
    run_backtest,
    run_long_short_backtest,
    run_walk_forward,
)
from tests.test_quant_engine import make_synthetic_ohlcv


def test_fetch_data_handles_multiindex_and_empty():
    app.fetch_data.clear()
    raw = make_synthetic_ohlcv(n_days=140, seed=11)
    multi_cols = pd.MultiIndex.from_product([raw.columns, ["RELIANCE.NS"]])
    multi_df = pd.DataFrame(raw.values, index=raw.index, columns=multi_cols)

    with patch.object(app.yf, "download", return_value=multi_df) as mock_dl:
        out = app.fetch_data("RELIANCE.NS", period="1y")
        mock_dl.assert_called_once()
        assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert len(out) == 140

    app.fetch_data.clear()
    with patch.object(app.yf, "download", return_value=pd.DataFrame()):
        empty_out = app.fetch_data("INVALID.NS", period="1y")
        assert empty_out.empty


def test_fetch_multi_batch_and_fallback():
    app.fetch_multi.clear()
    app.fetch_data.clear()
    t1_df = make_synthetic_ohlcv(n_days=150, seed=1)
    t2_df = make_synthetic_ohlcv(n_days=150, seed=2)
    batch_df = pd.concat({"TCS.NS": t1_df}, axis=1)

    with patch.object(app.yf, "download", side_effect=[batch_df, t2_df]):
        res = app.fetch_multi(["TCS.NS", "INFY.NS"], period="1y")
        assert set(res.keys()) == {"TCS.NS", "INFY.NS"}
        assert len(res["TCS.NS"]) == 150
        assert len(res["INFY.NS"]) == 150


def test_plotly_chart_builders_return_figures():
    raw = make_synthetic_ohlcv(n_days=360, drift=0.001, seed=21)
    sig_df = generate_signals(detect_regime(compute_features(raw)))
    cfg = BacktestConfig(initial_capital=100_000.0, mc_exit_sims=50, random_seed=42)
    bt = run_backtest(sig_df, cfg)
    strat_rets = bt["equity"].pct_change().dropna()
    bench_eq = raw.loc[bt["equity"].index, "Close"]
    bench_eq = bench_eq / bench_eq.iloc[0] * 100_000.0
    bench_rets = bench_eq.pct_change().dropna()

    assert isinstance(app.plot_candlestick_with_signals(sig_df, bt["signals"]), go.Figure)
    assert isinstance(app.plot_equity_curve(bt["equity"], bench_eq, bt["equity"], "Base"), go.Figure)
    assert isinstance(app.plot_drawdown(bt["equity"]), go.Figure)
    assert isinstance(app.plot_monthly_returns(bt["equity"]), go.Figure)
    assert isinstance(app.plot_rolling_risk(strat_rets, bench_rets, window=30), go.Figure)
    assert isinstance(app.plot_mc_cone(sig_df["returns"].values, 1000.0, horizon=20, n_sims=50), go.Figure)
    assert isinstance(app.plot_factor_heatmap(sig_df), go.Figure)
    assert isinstance(app.plot_regime_timeline(sig_df), go.Figure)

    boot = bootstrap_sharpe_ci(strat_rets, n_bootstrap=100, seed=42)
    assert isinstance(app.plot_sharpe_bootstrap(boot["distribution"], boot["ci_low"], boot["ci_high"], boot["sharpe_mean"]), go.Figure)

    wf = run_walk_forward(sig_df, cfg, n_folds=3)
    assert isinstance(app.plot_walk_forward_results(wf), go.Figure)
    assert isinstance(app.plot_walk_forward_equity(wf, 100_000.0), go.Figure)

    fcorr = compute_factor_correlations(sig_df)
    assert isinstance(app.plot_factor_correlation_matrix(fcorr["static"]), go.Figure)
    assert isinstance(app.plot_rolling_factor_correlations(fcorr["rolling"]), go.Figure)

    sens = cost_sensitivity_analysis(sig_df, cfg, cost_range_bps=[0, 25, 50])
    be = find_breakeven_cost(sens)
    assert isinstance(app.plot_cost_sensitivity(sens, be), go.Figure)

    universe = {f"STK{i}.NS": make_synthetic_ohlcv(n_days=220, seed=30 + i) for i in range(6)}
    ic = compute_rolling_ic(universe, forward_days=[5], rolling_window=20)
    assert isinstance(app.plot_rolling_ic(ic), go.Figure)
    ls = run_long_short_backtest(universe, top_n=2, bottom_n=2, rebalance_freq=15)
    assert isinstance(app.plot_long_short_equity(ls), go.Figure)
    assert isinstance(app.plot_ls_monthly_returns(ls["ls_returns"]), go.Figure)


def test_fetch_multi_partial_columns_falls_back_cleanly():
    app.fetch_multi.clear()
    app.fetch_data.clear()
    partial_df = make_synthetic_ohlcv(n_days=150, seed=3)[["Open", "Close"]]
    full_tcs = make_synthetic_ohlcv(n_days=150, seed=4)
    full_infy = make_synthetic_ohlcv(n_days=150, seed=5)
    batch_df = pd.concat({"TCS.NS": partial_df, "INFY.NS": full_infy}, axis=1)

    with patch.object(app.yf, "download", side_effect=[batch_df, full_tcs]):
        res = app.fetch_multi(["TCS.NS", "INFY.NS"], period="1y")
        assert set(res.keys()) == {"TCS.NS", "INFY.NS"}
        assert list(res["TCS.NS"].columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_streamlit_app_smoke_renders_without_exception():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception
    assert len(at.sidebar) > 0


def test_streamlit_app_single_stock_run_mocked():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    single_df = make_synthetic_ohlcv(n_days=300, drift=0.001, seed=101)

    def fake_download(ticker, **kwargs):
        return single_df.copy()

    app.fetch_data.clear()
    with patch("yfinance.download", side_effect=fake_download):
        at = AppTest.from_file(str(app_path))
        at.run(timeout=20)
        at.sidebar.button[0].click().run(timeout=30)
        assert not at.exception
        assert not at.error
        assert at.session_state["results_v2"]["mode"] == "single"
        assert "VaR (95%) (%)" in at.session_state["results_v2"]["metrics"]


def test_streamlit_app_cross_sectional_run_mocked():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    cache = {}

    def fake_download(tickers, **kwargs):
        if isinstance(tickers, list):
            frames = {}
            for idx, sym in enumerate(tickers):
                if sym not in cache:
                    cache[sym] = make_synthetic_ohlcv(n_days=260, drift=0.0002 * (idx - 4), seed=400 + idx)
                frames[sym] = cache[sym]
            return pd.concat(frames, axis=1)
        if tickers not in cache:
            cache[tickers] = make_synthetic_ohlcv(n_days=260, drift=0.0004, seed=999)
        return cache[tickers].copy()

    app.fetch_data.clear()
    app.fetch_multi.clear()
    with patch("yfinance.download", side_effect=fake_download):
        at = AppTest.from_file(str(app_path))
        at.run(timeout=20)
        at.sidebar.radio[0].set_value("Cross-Sectional").run(timeout=20)
        at.sidebar.button[0].click().run(timeout=45)
        assert not at.exception
        assert not at.error
        res = at.session_state["results_v2"]
        assert res["mode"] == "cross_sectional"
        assert len(res["port_bt"]["rebalance_log"]) >= 1
        assert "avg_exposure_pct" in res["port_bt"]


def test_no_emojis_or_pictographs_in_repo_files():
    repo_root = Path(__file__).resolve().parent.parent
    scan_exts = {".py", ".md", ".yml", ".yaml", ".json", ".toml", ".txt", ".cfg"}
    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
    for path in repo_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in scan_exts:
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8")
        bad = [
            (ch, hex(ord(ch)))
            for ch in text
            if (
                ord(ch) >= 0x1F000
                or 0x2600 <= ord(ch) <= 0x27BF
                or ord(ch) == 0xFE0F
                or ord(ch) == 0x25C8
                or 0x2460 <= ord(ch) <= 0x2470
            )
        ]
        rel = path.relative_to(repo_root)
        assert not bad, f"Unexpected emoji/pictograph characters in {rel}: {bad}"

