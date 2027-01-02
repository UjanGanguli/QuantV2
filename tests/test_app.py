# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Tests for Streamlit UI helpers, Plotly chart builders, and mocked yfinance data layer."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

if "yfinance" not in sys.modules:
    sys.modules["yfinance"] = MagicMock()

import app
from quantv2.core.quant_engine import (
    BacktestConfig,
    bootstrap_sharpe_ci,
    compute_factor_correlations,
    compute_features,
    compute_rolling_ic,
    compute_top_drawdowns,
    cost_sensitivity_analysis,
    detect_regime,
    find_breakeven_cost,
    generate_signals,
    run_backtest,
    run_long_short_backtest,
    run_walk_forward,
)
from quantv2.data import data_layer
from quantv2.ui import charts
from quantv2.ui.views.news import ALL_SOURCES_OPTION, classify_headline_tone, filter_news_by_source, get_news_sources
from tests.test_quant_engine import make_synthetic_ohlcv


def test_fetch_data_handles_multiindex_and_empty():
    data_layer.fetch_data.clear()
    raw = make_synthetic_ohlcv(n_days=140, seed=11)
    multi_cols = pd.MultiIndex.from_product([raw.columns, ["RELIANCE.NS"]])
    multi_df = pd.DataFrame(raw.values, index=raw.index, columns=multi_cols)

    with patch.object(data_layer.yf, "download", return_value=multi_df) as mock_dl:
        out = data_layer.fetch_data("RELIANCE.NS", period="1y")
        mock_dl.assert_called_once()
        assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert len(out) == 140

    data_layer.fetch_data.clear()
    with patch.object(data_layer.yf, "download", return_value=pd.DataFrame()):
        empty_out = data_layer.fetch_data("INVALID.NS", period="1y")
        assert empty_out.empty


def test_fetch_data_aligns_aware_benchmark_with_naive_prices():
    data_layer.fetch_data.clear()
    prices = make_synthetic_ohlcv(n_days=140)
    benchmark = prices.tz_localize("UTC").tz_convert("Asia/Kolkata")

    with patch.object(data_layer.yf, "download", side_effect=[prices, benchmark]):
        stock = data_layer.fetch_data("RELIANCE.NS")
        nifty = data_layer.fetch_data("^NSEI")

    common = stock.index.intersection(nifty.index)
    assert common.equals(prices.index)
    pd.testing.assert_series_equal(nifty.loc[common, "Close"], prices["Close"], check_freq=False)


def test_fetch_multi_aligns_aware_batch_with_naive_fallback():
    data_layer.fetch_multi.clear()
    data_layer.fetch_data.clear()
    prices = make_synthetic_ohlcv(n_days=140)
    aware = prices.tz_localize("UTC").tz_convert("America/New_York")
    batch = pd.concat({"TCS.NS": aware}, axis=1)

    with patch.object(data_layer.yf, "download", side_effect=[batch, prices]):
        result = data_layer.fetch_multi(["TCS.NS", "INFY.NS"])

    combined = result["TCS.NS"].join(result["INFY.NS"].add_suffix("_fallback"))
    assert combined.index.equals(prices.index)


def test_fetch_multi_batch_and_fallback():
    data_layer.fetch_multi.clear()
    data_layer.fetch_data.clear()
    t1_df = make_synthetic_ohlcv(n_days=150, seed=1)
    t2_df = make_synthetic_ohlcv(n_days=150, seed=2)
    batch_df = pd.concat({"TCS.NS": t1_df}, axis=1)

    with patch.object(data_layer.yf, "download", side_effect=[batch_df, t2_df]):
        res = data_layer.fetch_multi(["TCS.NS", "INFY.NS"], period="1y")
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

    assert isinstance(charts.plot_candlestick_with_signals(sig_df, bt["signals"]), go.Figure)
    assert isinstance(charts.plot_equity_curve(bt["equity"], bench_eq, bt["equity"], "Base"), go.Figure)
    assert isinstance(charts.plot_drawdown(bt["equity"]), go.Figure)
    assert isinstance(charts.plot_monthly_returns(bt["equity"]), go.Figure)
    assert isinstance(charts.plot_rolling_risk(strat_rets, bench_rets, window=30), go.Figure)
    assert isinstance(charts.plot_mc_cone(sig_df["returns"].values, 1000.0, horizon=20, n_sims=50), go.Figure)
    assert isinstance(charts.plot_factor_heatmap(sig_df), go.Figure)
    assert isinstance(charts.plot_regime_timeline(sig_df), go.Figure)

    boot = bootstrap_sharpe_ci(strat_rets, n_bootstrap=100, seed=42)
    assert isinstance(
        charts.plot_sharpe_bootstrap(boot["distribution"], boot["ci_low"], boot["ci_high"], boot["sharpe_mean"]),
        go.Figure,
    )

    wf = run_walk_forward(sig_df, cfg, n_folds=3)
    assert isinstance(charts.plot_walk_forward_results(wf), go.Figure)
    assert isinstance(charts.plot_walk_forward_equity(wf, 100_000.0), go.Figure)

    fcorr = compute_factor_correlations(sig_df)
    assert isinstance(charts.plot_factor_correlation_matrix(fcorr["static"]), go.Figure)
    assert isinstance(charts.plot_rolling_factor_correlations(fcorr["rolling"]), go.Figure)

    sens = cost_sensitivity_analysis(sig_df, cfg, cost_range_bps=[0, 25, 50])
    be = find_breakeven_cost(sens)
    assert isinstance(charts.plot_cost_sensitivity(sens, be), go.Figure)

    universe = {f"STK{i}.NS": make_synthetic_ohlcv(n_days=220, seed=30 + i) for i in range(6)}
    ic = compute_rolling_ic(universe, forward_days=[5], rolling_window=20)
    assert isinstance(charts.plot_rolling_ic(ic), go.Figure)
    ls = run_long_short_backtest(universe, top_n=2, bottom_n=2, rebalance_freq=15)
    assert isinstance(charts.plot_long_short_equity(ls), go.Figure)
    assert isinstance(charts.plot_ls_monthly_returns(ls["ls_returns"]), go.Figure)


def test_fetch_multi_partial_columns_falls_back_cleanly():
    data_layer.fetch_multi.clear()
    data_layer.fetch_data.clear()
    partial_df = make_synthetic_ohlcv(n_days=150, seed=3)[["Open", "Close"]]
    full_tcs = make_synthetic_ohlcv(n_days=150, seed=4)
    full_infy = make_synthetic_ohlcv(n_days=150, seed=5)
    batch_df = pd.concat({"TCS.NS": partial_df, "INFY.NS": full_infy}, axis=1)

    with patch.object(data_layer.yf, "download", side_effect=[batch_df, full_tcs]):
        res = data_layer.fetch_multi(["TCS.NS", "INFY.NS"], period="1y")
        assert set(res.keys()) == {"TCS.NS", "INFY.NS"}
        assert list(res["TCS.NS"].columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_streamlit_app_smoke_renders_without_exception():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=15)
    assert not at.exception
    assert len(at.sidebar) > 0


def assert_csv_download(downloads, filename, expected):
    matches = [call.kwargs for call in downloads.call_args_list if call.kwargs.get("file_name") == filename]
    assert len(matches) == 1
    assert matches[0]["mime"] == "text/csv"
    assert matches[0]["data"].decode("utf-8") == expected


def test_streamlit_app_single_stock_run_mocked():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    single_df = make_synthetic_ohlcv(n_days=300, drift=0.001, seed=101)

    def fake_download(ticker, **kwargs):
        return single_df.copy()

    app.fetch_data.clear()
    with (
        patch("yfinance.download", side_effect=fake_download),
        patch.object(app.st, "download_button", wraps=app.st.download_button) as downloads,
    ):
        at = AppTest.from_file(str(app_path))
        at.run(timeout=20)
        at.sidebar.button[0].click().run(timeout=30)
        assert not at.exception
        assert not at.error
        assert at.session_state["results_v2"]["mode"] == "single"
        assert "VaR (95%) (%)" in at.session_state["results_v2"]["metrics"]
        res = at.session_state["results_v2"]
        symbol = res["ticker"].removesuffix(".NS")
        episodes = compute_top_drawdowns(res["bt_result"]["equity"], top_k=5)
        assert_csv_download(downloads, f"{symbol}_top_drawdowns.csv", episodes.to_csv(index=False))
        rolling = pd.DataFrame(res["factor_corr"]["rolling"])
        assert_csv_download(downloads, f"{symbol}_rolling_factor_correlations.csv", rolling.to_csv(index_label="date"))

        copy_buttons = [b for b in at.button if b.key == "w_copy_run_summary"]
        assert copy_buttons
        copy_buttons[0].click().run(timeout=20)
        assert not at.exception
        assert any("Run summary copied" in s.value for s in at.success)


def test_build_run_summary_text_handles_full_and_missing_metrics():
    from quantv2.ui.views.single_stock import build_run_summary_text

    full = build_run_summary_text(
        ticker="RELIANCE.NS",
        metrics={
            "Total Return (%)": 24.5,
            "CAGR (%)": 11.2,
            "Sharpe Ratio": 1.35,
            "Max Drawdown (%)": -8.4,
            "Sortino Ratio": 1.8,
            "Calmar Ratio": 1.33,
            "Ann. Volatility (%)": 16.0,
            "Tail Ratio": 1.2,
            "Beta": 0.75,
            "Alpha (ann.)": 4.5,
            "Information Ratio": 0.65,
            "Tracking Error (%)": 9.1,
        },
        run_context={
            "period": "5y",
            "ma_fast": 20,
            "ma_slow": 50,
            "execution_timing": "next_open",
            "cost_bps": 15,
        },
        total_costs=1250.0,
        initial_capital=100_000.0,
    )
    assert "RELIANCE.NS" in full
    assert "+24.5%" in full
    assert "Sharpe: 1.35" in full
    assert "Beta: 0.75" in full
    assert "Cost Drag: 1.25%" in full

    minimal = build_run_summary_text(ticker="TCS.NS", metrics={}, run_context=None)
    assert "TCS.NS" in minimal
    assert "Total Return: N/A%" in minimal
    assert "Sharpe: N/A" in minimal


def test_build_copy_summary_script_escapes_html_breakout():
    from quantv2.ui.views.single_stock import build_copy_summary_script

    script = build_copy_summary_script('</script><b>&"x"</b>')
    assert "</script><b>" not in script
    assert chr(92) + "u003c/script" + chr(92) + "u003e" in script
    assert chr(92) + "u0026" in script
    assert script.count("</script>") == 1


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
    with (
        patch("yfinance.download", side_effect=fake_download),
        patch.object(app.st, "download_button", wraps=app.st.download_button) as downloads,
    ):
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
        episodes = compute_top_drawdowns(res["port_bt"]["equity"], top_k=5)
        assert_csv_download(downloads, "portfolio_top_drawdowns.csv", episodes.to_csv(index=False))

        sector_boxes = [sb for sb in at.selectbox if sb.key == "w_universe_sector_filter"]
        assert sector_boxes
        assert sector_boxes[0].value == "All Sectors"
        non_all_options = [opt for opt in sector_boxes[0].options if opt != "All Sectors"]
        assert non_all_options
        sector_boxes[0].set_value(non_all_options[0]).run(timeout=20)
        assert not at.exception
        sector_boxes[0].set_value("All Sectors").run(timeout=20)
        assert not at.exception


def test_universe_sector_filter_handles_selection_and_missing_values():
    from quantv2.ui.views.cross_sectional import filter_universe_by_sector, get_universe_sector_options

    df = pd.DataFrame(
        {
            "rank": [1, 2, 3, 4],
            "name": ["TCS", "Reliance", "UnknownCo", "HDFC Bank"],
            "sector": ["IT", "Energy", None, ""],
        }
    )
    options = get_universe_sector_options(df)
    assert options == ["All Sectors", "Energy", "IT", "Other"]

    it_only = filter_universe_by_sector(df, "IT")
    assert list(it_only["name"]) == ["TCS"]

    other_only = filter_universe_by_sector(df, "Other")
    assert list(other_only["name"]) == ["UnknownCo", "HDFC Bank"]

    all_rows = filter_universe_by_sector(df, "All Sectors")
    assert len(all_rows) == 4

    no_sector_col = pd.DataFrame({"rank": [1], "name": ["TCS"]})
    assert get_universe_sector_options(no_sector_col) == ["All Sectors"]
    assert len(filter_universe_by_sector(no_sector_col, "IT")) == 1


def test_preset_round_trip_and_guards_and_cache_refresh():
    preset = {
        "mode": "Cross-Sectional",
        "top_n": 4,
        "port_method": "risk_parity",
        "max_sector_pct": 0.4,
        "rank_buffer": 3,
        "cs_regime_scale": True,
        "use_custom_dates": True,
        "start_date": "2022-01-03",
        "end_date": "2024-06-28",
        "ma_fast": 15,
        "ma_slow": 60,
        "target_vol": 0.12,
        "max_position": 0.80,
        "use_wilder_rsi": False,
        "risk_free_rate": 0.055,
    }
    fake_state = {}
    with patch.object(app.st, "session_state", fake_state):
        app.sync_preset_to_session_state(preset)

    assert fake_state["w_mode"] == "Cross-Sectional"
    assert fake_state["w_top_n"] == 4
    assert fake_state["w_port_method"] == "risk_parity"
    assert fake_state["w_max_sector_pct_num"] == 40
    assert fake_state["w_cs_regime_scale"] is True
    assert fake_state["w_target_vol_pct"] == 12
    assert fake_state["w_max_position_pct"] == 80
    assert fake_state["w_use_wilder_rsi"] is False
    assert fake_state["w_risk_free_rate_pct"] == 5.5

    overrides = app._apply_preset_overrides({"ma_fast": 20, "ma_slow": 50, "use_wilder_rsi": True}, preset)
    assert overrides["ma_fast"] == 15
    assert overrides["ma_slow"] == 60
    assert overrides["use_wilder_rsi"] is False
    assert overrides["start_date"] == "2022-01-03"

    # Guard tests in AppTest: Fast MA >= Slow MA blocks execution, Refresh button clears caches
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    at.sidebar.number_input(key="w_ma_fast").set_value(50).run(timeout=15)
    at.sidebar.number_input(key="w_ma_slow").set_value(20).run(timeout=15)
    run_btn = [b for b in at.sidebar.button if b.label == "Run Strategy"][0]
    run_btn.click().run(timeout=20)
    assert any("Fast MA must be strictly smaller" in e.value for e in at.error)

    refresh_btn = [b for b in at.sidebar.button if b.label == "Refresh Market Data"][0]
    refresh_btn.click().run(timeout=20)
    assert any("cache cleared" in s.value.lower() for s in at.success)


def test_news_normalization_and_category_dedup():
    data_layer.fetch_ticker_news.clear()
    data_layer.fetch_category_news.clear()

    nested_item = {
        "id": "n1",
        "content": {
            "title": "Nifty 50 hits fresh record on banking inflows",
            "summary": "Broad-based rally led by private banks.",
            "pubDate": "2026-12-01T14:35:00Z",
            "provider": {"displayName": "Reuters"},
            "clickThroughUrl": {"url": "https://finance.yahoo.com/news/nifty-record.html"},
        },
    }
    legacy_unsafe_item = {
        "title": "RBI holds policy rate steady",
        "publisher": "Economic Times",
        "link": "javascript:alert(1)",
        "providerPublishTime": 1796200000,
    }
    dup_item = dict(nested_item)

    fake_ticker = MagicMock()
    fake_ticker.news = [nested_item, legacy_unsafe_item, dup_item]

    with patch.object(data_layer.yf, "Ticker", return_value=fake_ticker):
        articles = data_layer.fetch_category_news("Banking & Financials", limit=10)
        assert len(articles) == 2
        assert articles[0]["title"] == "RBI holds policy rate steady"
        assert articles[0]["link"] == ""
        assert articles[1]["link"] == "https://finance.yahoo.com/news/nifty-record.html"
        assert articles[1]["publisher"] == "Reuters"


def test_market_news_mode_renders_with_mocked_yfinance():
    data_layer.fetch_ticker_news.clear()
    data_layer.fetch_category_news.clear()

    sample_news = [
        {
            "id": "m1",
            "content": {
                "title": "IT exporters gain on strong US cloud budgets",
                "summary": "Large-cap IT shares advance in Mumbai trading.",
                "pubDate": "2026-12-05T10:00:00Z",
                "provider": {"displayName": "Bloomberg"},
                "canonicalUrl": {"url": "https://finance.yahoo.com/news/it-exporters.html"},
            },
        }
    ]
    fake_ticker = MagicMock()
    fake_ticker.news = sample_news

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    with patch("yfinance.Ticker", return_value=fake_ticker):
        at = AppTest.from_file(str(app_path))
        at.run(timeout=20)
        at.sidebar.radio[0].set_value("Market News").run(timeout=20)
        assert not at.exception
        assert not at.error
        assert any("IT exporters gain" in m.value for m in at.markdown)

        # Resetting when already at defaults causes no error
        reset_btns = [b for b in at.button if b.key == "w_news_reset_filters"]
        assert reset_btns
        reset_btns[0].click().run(timeout=20)
        assert not at.exception

        # Apply filters, then reset in one click
        at.sidebar.selectbox(key="w_news_recency").set_value("Last 24h")
        at.sidebar.text_input(key="w_news_tickers").set_value("RELIANCE")
        at.sidebar.text_input(key="w_news_keyword").set_value("cloud").run(timeout=20)
        assert at.sidebar.text_input(key="w_news_keyword").value == "cloud"

        reset_btns = [b for b in at.button if b.key == "w_news_reset_filters"]
        reset_btns[0].click().run(timeout=20)
        assert not at.exception
        assert at.sidebar.selectbox(key="w_news_category").value == "India Equities & Indices"
        assert at.sidebar.selectbox(key="w_news_recency").value == "All"
        assert at.sidebar.text_input(key="w_news_tickers").value == ""
        assert at.sidebar.text_input(key="w_news_keyword").value == ""
        assert at.sidebar.slider(key="w_news_limit").value == 20


def test_starter_presets_and_per_mode_state_persistence():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    cache = {}

    def fake_download(tickers, **kwargs):
        if isinstance(tickers, list):
            frames = {}
            for idx, sym in enumerate(tickers):
                if sym not in cache:
                    cache[sym] = make_synthetic_ohlcv(n_days=260, drift=0.0002 * (idx - 4), seed=700 + idx)
                frames[sym] = cache[sym]
            return pd.concat(frames, axis=1)
        if tickers not in cache:
            cache[tickers] = make_synthetic_ohlcv(n_days=260, drift=0.0008, seed=777)
        return cache[tickers].copy()

    data_layer.fetch_data.clear()
    data_layer.fetch_multi.clear()
    with patch("yfinance.download", side_effect=fake_download):
        at = AppTest.from_file(str(app_path))
        at.run(timeout=20)

        # Clicking landing starter preset "Load: Momentum Core" switches cleanly to Cross-Sectional
        momentum_btn = [b for b in at.button if b.label == "Load: Momentum Core"][0]
        momentum_btn.click().run(timeout=20)
        assert at.sidebar.radio[0].value == "Cross-Sectional"
        assert at.sidebar.selectbox(key="w_port_method").value == "risk_parity"

        # Switch to Single Stock, run it, switch to Cross-Sectional, run it, and switch back
        at.sidebar.radio[0].set_value("Single Stock").run(timeout=20)
        at.sidebar.button[0].click().run(timeout=30)
        assert "results_single_v2" in at.session_state

        at.sidebar.radio[0].set_value("Cross-Sectional").run(timeout=20)
        at.sidebar.button[0].click().run(timeout=45)
        assert "results_cs_v2" in at.session_state

        # Switching back preserves previous Single Stock results without clearing them
        at.sidebar.radio[0].set_value("Single Stock").run(timeout=20)
        assert not at.exception
        assert any("Active Run:" in c.value for c in at.caption)


def test_post_preset_manual_edits_and_lazy_single_stock_news():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    single_df = make_synthetic_ohlcv(n_days=300, drift=0.001, seed=808)

    data_layer.fetch_data.clear()
    with patch("yfinance.download", return_value=single_df), patch("yfinance.Ticker") as mock_ticker:
        at = AppTest.from_file(str(app_path))
        at.run(timeout=20)

        # Apply starter preset, then override Fast MA manually before clicking Run Strategy
        balanced_btn = [b for b in at.button if b.label == "Load: Balanced Swing"][0]
        balanced_btn.click().run(timeout=20)
        at.sidebar.number_input(key="w_ma_fast").set_value(15).run(timeout=15)
        at.sidebar.button[0].click().run(timeout=30)

        assert not at.exception
        assert at.session_state["results_single_v2"]["run_context"]["ma_fast"] == 15
        # Lazy Stock & Sector News tab must not invoke yfinance.Ticker during normal Single-Stock backtests
        mock_ticker.assert_not_called()


def test_indian_equity_news_tone_keywords():
    for headline in (
        "Company declares dividend",
        "Board announces buyback",
        "Company secures new order",
        "Company plans expansion",
        "Regulator grants approval",
        "Operating margin improves",
    ):
        assert classify_headline_tone(headline) == "Positive", headline
    for summary in (
        "Regulator imposes penalty",
        "Company in default",
        "Regulator opens probe",
        "Company announces layoff",
        "Demand slowdown",
        "EARNINGS MISS EXPECTATIONS",
    ):
        assert classify_headline_tone("Quarterly update", summary) == "Negative", summary


def test_ambiguous_news_tone_keywords_require_financial_context():
    for headline in (
        "Court issues order",
        "Sort rows in alphabetical order",
        "Candidate wins by a narrow margin",
        "Page margin settings",
        "Do not miss tonight's show",
        "Miss India crowned",
        "Border commission meets today",
    ):
        assert classify_headline_tone(headline) == "Neutral", headline
    assert classify_headline_tone("Buyback announced amid probe") == "Neutral"
    assert classify_headline_tone("Operating margin declines") == "Negative"
    assert classify_headline_tone("Company", "won a major order") == "Positive"


def test_news_tone_classification_recency_and_custom_ticker_notice():
    assert classify_headline_tone("Nifty rallies to record high on strong inflows") == "Positive"
    assert classify_headline_tone("Bank shares slump after rate cut warning") == "Negative"
    assert classify_headline_tone("Quarterly exchange settlement calendar published") == "Neutral"

    data_layer.fetch_ticker_news.clear()
    data_layer.fetch_category_news.clear()
    now_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    old_iso = (datetime.now(timezone.utc) - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ")

    fake_ticker = MagicMock()
    fake_ticker.news = [
        {
            "id": "recent1",
            "content": {
                "title": "Reliance surges on telecom growth",
                "summary": "Strong quarterly numbers.",
                "pubDate": now_iso,
                "provider": {"displayName": "Reuters"},
                "canonicalUrl": {"url": "https://finance.yahoo.com/news/recent.html"},
            },
        },
        {
            "id": "old1",
            "content": {
                "title": "Old market wrap from last week",
                "summary": "Archive story.",
                "pubDate": old_iso,
                "provider": {"displayName": "Reuters"},
                "canonicalUrl": {"url": "https://finance.yahoo.com/news/old.html"},
            },
        },
    ]

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    with patch("yfinance.Ticker", return_value=fake_ticker):
        at = AppTest.from_file(str(app_path))
        at.run(timeout=20)
        at.sidebar.radio[0].set_value("Market News").run(timeout=20)
        at.sidebar.selectbox(key="w_news_recency").set_value("Last 24h").run(timeout=20)
        at.sidebar.text_input(key="w_news_tickers").set_value("RELIANCE").run(timeout=20)
        assert not at.exception
        assert any("Custom ticker filter active" in i.value for i in at.info)
        assert any("Reliance surges" in m.value for m in at.markdown)
        assert not any("Old market wrap" in m.value for m in at.markdown)


def test_finance_glossary_mode_renders_and_filters():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    at.sidebar.radio[0].set_value("Finance Glossary").run(timeout=20)
    assert not at.exception
    assert not at.error
    assert any("Sharpe Ratio" in m.value for m in at.markdown)

    at.text_input(key="w_glossary_search_main").set_value("Expected Shortfall").run(timeout=20)
    assert not at.exception
    assert any("CVaR (Conditional VaR / <mark>Expected Shortfall</mark>)" in m.value for m in at.markdown)
    assert not any("MACD Histogram" in m.value for m in at.markdown)


def test_glossary_csv_export_contains_all_entries_and_quotes_commas():
    import csv
    import io

    from quantv2.ui.views.glossary import GLOSSARY_ENTRIES, build_glossary_csv

    csv_text = build_glossary_csv().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(csv_text)))

    expected_terms = [e["term"] for e in GLOSSARY_ENTRIES]
    assert [r["term"] for r in rows] == expected_terms
    assert len(rows) == len(set(expected_terms))

    # Commas inside definitions remain intact as single fields
    turnover_row = next(r for r in rows if r["term"] == "Turnover")
    assert "," in turnover_row["plain_meaning"]
    assert turnover_row["plain_meaning"] == GLOSSARY_ENTRIES[0]["plain_meaning"]


def test_highlight_glossary_match_preserves_case_and_escapes_html():
    from quantv2.ui.views.glossary import highlight_glossary_match

    # Empty or whitespace query leaves text escaped and unhighlighted
    assert highlight_glossary_match("Sharpe Ratio", "   ") == "Sharpe Ratio"

    # Case-insensitive match preserves original casing
    highlighted = highlight_glossary_match("Sharpe Ratio & Sortino", "sharpe")
    assert highlighted == "<mark>Sharpe</mark> Ratio &amp; Sortino"

    # Regex metacharacters and HTML payloads are safely escaped
    special = highlight_glossary_match("Formula (A + B) < 10", "(a + b)")
    assert special == "Formula <mark>(A + B)</mark> &lt; 10"
    xss = highlight_glossary_match("Test <script>alert(1)</script>", "<script>")
    assert "<script>" not in xss
    assert "<mark>&lt;script&gt;</mark>" in xss


def test_holdings_correlation_plot_and_wf_sidebar_controls():
    import numpy as np
    import pandas as pd

    from quantv2.ui.charts import plot_holdings_correlation

    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=80)
    universe = {}
    for idx, ticker in enumerate(["RELIANCE.NS", "TCS.NS", "INFY.NS"]):
        rets = rng.normal(0.0005 * (idx + 1), 0.015, size=len(dates))
        close = 100.0 * np.cumprod(1.0 + rets)
        universe[ticker] = pd.DataFrame({"Close": close}, index=dates)

    fig = plot_holdings_correlation(universe, ["RELIANCE.NS", "TCS.NS", "INFY.NS"], window=60)
    assert len(fig.data) == 1
    assert len(fig.data[0].z) == 3
    for i in range(3):
        assert fig.data[0].z[i][i] == 1.0

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    assert not at.exception
    assert not at.error
    at.sidebar.toggle(key="w_run_wf").set_value(True).run(timeout=20)
    at.sidebar.slider(key="w_wf_train_pct_num").set_value(60).run(timeout=20)
    at.sidebar.selectbox(key="w_wf_objective").set_value("calmar").run(timeout=20)
    assert not at.exception
    assert not at.error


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


def test_open_source_governance_and_attribution_files():
    import yaml

    repo_root = Path(__file__).resolve().parent.parent
    required_files = [
        "LICENSE",
        "NOTICE",
        "AUTHORS.md",
        "CITATION.cff",
        "CODE_OF_CONDUCT.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        ".github/CODEOWNERS",
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".github/ISSUE_TEMPLATE/bug_report.yml",
        ".github/ISSUE_TEMPLATE/feature_request.yml",
        ".github/ISSUE_TEMPLATE/config.yml",
    ]
    for rel_path in required_files:
        assert (repo_root / rel_path).is_file(), f"Missing open-source governance file: {rel_path}"

    license_text = (repo_root / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright (c) 2026 Ujan Ganguli" in license_text

    for doc in ("NOTICE", "AUTHORS.md", "README.md"):
        content = (repo_root / doc).read_text(encoding="utf-8")
        assert "Ujan Ganguli" in content, f"Missing creator attribution in {doc}"
        assert "Shashank Singh" in content, f"Missing lead developer attribution in {doc}"

    cff = yaml.safe_load((repo_root / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["license"] == "MIT"
    author_names = [(a["given-names"], a["family-names"]) for a in cff["authors"]]
    assert ("Ujan", "Ganguli") in author_names
    assert ("Shashank", "Singh") in author_names

    issue_cfg = yaml.safe_load((repo_root / ".github/ISSUE_TEMPLATE/config.yml").read_text(encoding="utf-8"))
    assert issue_cfg["contact_links"]
    codeowners = (repo_root / ".github/CODEOWNERS").read_text(encoding="utf-8")
    assert "@UjanGanguli" in codeowners
    assert "@ShashankS1011" in codeowners

    for py_path in repo_root.rglob("*.py"):
        if ".venv" in py_path.parts or "__pycache__" in py_path.parts:
            continue
        header = py_path.read_text(encoding="utf-8")[:200]
        assert "SPDX-FileCopyrightText: 2026 Ujan Ganguli" in header, f"Missing SPDX copyright in {py_path}"
        assert "SPDX-License-Identifier: MIT" in header, f"Missing SPDX license id in {py_path}"


def test_print_friendly_summary_toggle():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    assert not at.exception
    toggle = at.toggle(key="w_print_friendly")
    assert toggle.label == "Print-Friendly Summary"
    assert toggle.value is False

    toggle.set_value(True).run(timeout=20)
    assert not at.exception
    assert any("stSidebar" in m.value and "@media print" in m.value for m in at.markdown)

    at.toggle(key="w_print_friendly").set_value(False).run(timeout=20)
    assert not at.exception
    assert not any("stSidebar" in m.value and "@media print" in m.value for m in at.markdown)


def test_resolve_query_ticker_validation():
    assert app.resolve_query_ticker(None) is None
    assert app.resolve_query_ticker("") is None
    assert app.resolve_query_ticker("   ") is None
    assert app.resolve_query_ticker("<script>alert(1)</script>") is None
    assert app.resolve_query_ticker("BAD TICKER!") is None
    assert app.resolve_query_ticker("infy") == "INFY.NS"
    assert app.resolve_query_ticker("TCS.NS") == "TCS.NS"
    assert app.resolve_query_ticker(["HDFCBANK"]) == "HDFCBANK.NS"


def test_query_param_ticker_roundtrip_and_invalid_fallback():
    app_path = Path(__file__).resolve().parent.parent / "app.py"

    # Opening a shared link selects the ticker from the address
    at = AppTest.from_file(str(app_path))
    at.query_params["ticker"] = "TCS"
    at.run(timeout=20)
    assert not at.exception
    assert at.sidebar.selectbox(key="w_selected_ticker").value == "TCS.NS"
    assert at.query_params["ticker"] == "TCS.NS"

    # Changing ticker updates the address
    at.sidebar.selectbox(key="w_selected_ticker").set_value("INFY.NS").run(timeout=20)
    assert not at.exception
    assert at.query_params["ticker"] == "INFY.NS"

    # Invalid values fall back cleanly to the default without breaking the page
    at_bad = AppTest.from_file(str(app_path))
    at_bad.query_params["ticker"] = "INVALID!!!"
    at_bad.run(timeout=20)
    assert not at_bad.exception
    default_ticker = list(app.STOCK_UNIVERSE.keys())[0]
    assert at_bad.sidebar.selectbox(key="w_selected_ticker").value == default_ticker


def test_single_stock_run_shows_clear_error_on_empty_price_history():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    with patch("quantv2.ui.views.single_stock.fetch_data", return_value=pd.DataFrame()):
        at = AppTest.from_file(str(app_path))
        at.run(timeout=20)
        run_buttons = [b for b in at.sidebar.button if b.label == "Run Strategy"]
        assert run_buttons
        run_buttons[0].click().run(timeout=20)
        assert not at.exception
        assert any("Could not fetch data" in err.value for err in at.error)


def test_ui_declutter_layout_markers():
    source = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    assert 'st.markdown("###")' not in source
    assert 'with st.expander("Templates & Data", expanded=False):' in source
    assert 'with st.expander("What\'s New in v2", expanded=False):' in source
    assert "Available Universe ({len(STOCK_UNIVERSE)} stocks)" in source
    assert ".block-container { padding-top: 4.5rem;" in source


def test_compute_date_preset_range_and_short_history_clamping():
    from datetime import date

    ref_end = date(2026, 6, 15)
    s_1y, e_1y = app.compute_date_preset_range("1Y", end_date=ref_end)
    assert e_1y == ref_end
    assert (e_1y - s_1y).days == 365

    s_3y, _ = app.compute_date_preset_range("3Y", end_date=ref_end)
    assert (ref_end - s_3y).days == 365 * 3

    s_5y, _ = app.compute_date_preset_range("5Y", end_date=ref_end)
    assert (ref_end - s_5y).days == 365 * 5

    s_max, _ = app.compute_date_preset_range("Max", end_date=ref_end)
    assert s_max == date(2000, 1, 1)

    # Short history clamps 5Y and Max without producing invalid dates
    short_min = date(2025, 1, 1)
    s_clamped, e_clamped = app.compute_date_preset_range("5Y", end_date=ref_end, min_available_date=short_min)
    assert s_clamped == short_min
    assert s_clamped < e_clamped

    # Single-day / same-day history still produces start < end
    s_same, e_same = app.compute_date_preset_range("Max", end_date=ref_end, min_available_date=ref_end)
    assert s_same < e_same


def test_date_range_presets_update_and_preserve_manual_dates():
    from datetime import date, timedelta

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=20)
    at.sidebar.toggle(key="w_use_custom_dates").set_value(True).run(timeout=20)
    assert not at.exception

    btn_1y = [b for b in at.sidebar.button if b.key == "w_date_preset_1y"]
    assert btn_1y
    btn_1y[0].click().run(timeout=20)
    assert not at.exception
    expected_end = date.today()
    expected_start_1y = expected_end - timedelta(days=365)
    assert at.sidebar.date_input(key="w_start_date").value == expected_start_1y
    assert at.sidebar.date_input(key="w_end_date").value == expected_end

    # Manual date edit after using a preset is preserved
    manual_start = date(2022, 2, 1)
    at.sidebar.date_input(key="w_start_date").set_value(manual_start).run(timeout=20)
    assert not at.exception
    assert at.sidebar.date_input(key="w_start_date").value == manual_start


def test_news_source_helpers_handle_missing_and_filter():
    articles = [
        {"title": "A", "publisher": "Reuters"},
        {"title": "B", "publisher": ""},
        {"title": "C"},
        {"title": "D", "publisher": "Bloomberg"},
        {"title": "E", "publisher": "Reuters"},
    ]
    sources = get_news_sources(articles)
    assert sources == [ALL_SOURCES_OPTION, "Bloomberg", "Reuters"]

    assert [a["title"] for a in filter_news_by_source(articles, ALL_SOURCES_OPTION)] == ["A", "B", "C", "D", "E"]
    assert [a["title"] for a in filter_news_by_source(articles, "Reuters")] == ["A", "E"]
    assert [a["title"] for a in filter_news_by_source(articles, "Bloomberg")] == ["D"]


def test_market_news_source_filter_in_app():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    sample_articles = [
        {
            "title": "Reuters market rally",
            "publisher": "Reuters",
            "published_at": "2026-01-02 10:00 UTC",
            "published_ts": 1767348000.0,
            "category": "India Equities & Indices",
            "source_ticker": "^NSEI",
            "link": "https://example.com/1",
            "summary": "Stocks surge.",
        },
        {
            "title": "Bloomberg macro update",
            "publisher": "Bloomberg",
            "published_at": "2026-01-02 09:00 UTC",
            "published_ts": 1767344400.0,
            "category": "India Equities & Indices",
            "source_ticker": "^NSEI",
            "link": "https://example.com/2",
            "summary": "Yields steady.",
        },
        {
            "title": "Unattributed headline",
            "publisher": "",
            "published_at": "2026-01-02 08:00 UTC",
            "published_ts": 1767340800.0,
            "category": "India Equities & Indices",
            "source_ticker": "^NSEI",
            "link": "https://example.com/3",
            "summary": "No publisher listed.",
        },
    ]

    with patch("quantv2.ui.views.news.fetch_category_news", return_value=[dict(a) for a in sample_articles]):
        at = AppTest.from_file(str(app_path))
        at.run(timeout=20)
        at.sidebar.radio[0].set_value("Market News").run(timeout=20)
        assert not at.exception
        source_box = at.selectbox(key="w_news_source")
        assert source_box.options == [ALL_SOURCES_OPTION, "Bloomberg", "Reuters"]
        assert any("Reuters market rally" in m.value for m in at.markdown)
        assert any("Bloomberg macro update" in m.value for m in at.markdown)

        source_box.set_value("Bloomberg").run(timeout=20)
        assert not at.exception
        assert any("Bloomberg macro update" in m.value for m in at.markdown)
        assert not any("Reuters market rally" in m.value for m in at.markdown)

        at.selectbox(key="w_news_source").set_value(ALL_SOURCES_OPTION).run(timeout=20)
        assert not at.exception
        assert any("Reuters market rally" in m.value for m in at.markdown)
        assert any("Bloomberg macro update" in m.value for m in at.markdown)
