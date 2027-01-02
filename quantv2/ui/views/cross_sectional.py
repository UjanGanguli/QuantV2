# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Cross-Sectional portfolio construction and analytics dashboard view."""

from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantv2.core.quant_engine import (
    BENCHMARK_TICKER,
    STOCK_SECTORS,
    STOCK_UNIVERSE,
    compute_metrics,
    compute_rolling_ic,
    compute_top_drawdowns,
    construct_portfolio_weights,
    preprocess_universe,
    rank_universe_cross_sectional,
    run_long_short_backtest,
    run_portfolio_backtest,
)
from quantv2.data.data_layer import (
    fetch_data,
    fetch_multi,
    fetch_multi_with_issues,
    validate_ohlcv_bars,
)
from quantv2.data.data_layer import (
    fetch_multi as _default_fetch_multi,
)
from quantv2.ui.charts import (
    CHART_LAYOUT,
    plot_drawdown,
    plot_equity_curve,
    plot_holdings_correlation,
    plot_long_short_equity,
    plot_ls_monthly_returns,
    plot_monthly_returns,
    plot_rolling_ic,
    plot_rolling_risk,
)
from quantv2.ui.views.helpers import (
    FACTOR_TOOLTIPS,
    count_active_holdings,
    dataframe_to_safe_csv_bytes,
    empty_filter_guidance,
    format_data_freshness,
    render_metric_card,
    safe_filename,
    short_window_warning,
)


def get_universe_sector_options(rank_df: pd.DataFrame) -> list[str]:
    """Build sorted sector filter options from universe table rows, including 'All Sectors'."""
    if rank_df.empty or "sector" not in rank_df.columns:
        return ["All Sectors"]
    sectors = {
        str(val).strip() or "Other"
        for val in rank_df["sector"].fillna("Other").tolist()
    }
    return ["All Sectors"] + sorted(sectors)


def filter_universe_by_sector(rank_df: pd.DataFrame, selected_sector: str) -> pd.DataFrame:
    """Return universe rows matching selected_sector, or all rows when 'All Sectors' is chosen."""
    if not selected_sector or selected_sector == "All Sectors" or "sector" not in rank_df.columns:
        return rank_df
    normalized = rank_df["sector"].fillna("Other").astype(str).str.strip().replace("", "Other")
    return rank_df[normalized == selected_sector].copy()


def handle_cross_sectional_mode(
    p: dict,
    run_btn: bool,
    initial_capital: float,
    risk_free_rate: float,
    period: str,
) -> bool:
    """Execute Cross-Sectional universe analytics on run and render stored results.

    Returns False if execution halted early due to a validation/data error.
    """
    if run_btn:
        cs_universe_tickers = p["cs_universe_tickers"]
        period = p["period"]
        start_date_str = p["start_date"]
        end_date_str = p["end_date"]
        top_n = p["top_n"]
        port_method = p["port_method"]
        max_sector_pct = p["max_sector_pct"]
        rank_buffer = p["rank_buffer"]
        run_long_short = p["run_long_short"]
        bottom_n = p["bottom_n"]
        rebal_freq = p["rebal_freq"]
        short_borrow_bps = float(p.get("short_borrow_bps", 100.0))
        run_ic = p["run_ic"]
        cs_regime_scale = p["cs_regime_scale"]
        use_vol_sizing = p["use_vol_sizing"]
        target_vol = p["target_vol"]
        max_position = p["max_position"]
        ma_fast = p["ma_fast"]
        ma_slow = p["ma_slow"]
        wt_mom = p["wt_mom"]
        wt_mr = p["wt_mr"]
        wt_vol = p["wt_vol"]
        regime_aware = p["regime_aware"]
        quality_filter = p["quality_filter"]
        initial_capital = p["initial_capital"]
        slippage = p["slippage"]
        commission = p["commission"]
        execution_timing = str(p.get("execution_timing", "next_open"))
        include_nse_charges = bool(p.get("include_nse_charges", False))
        risk_free_rate = p["risk_free_rate"]
        use_wilder_rsi = p["use_wilder_rsi"]

        if start_date_str and end_date_str and start_date_str >= end_date_str:
            st.error("Custom Start Date must be earlier than End Date.")
            return False
        if int(ma_fast) >= int(ma_slow):
            st.error("Fast MA must be strictly smaller than Slow MA.")
            return False

        if not cs_universe_tickers:
            st.error("Please select or enter at least one ticker for Cross-Sectional mode.")
            return False

        with st.spinner("Fetching data for entire universe..."):
            if fetch_multi is _default_fetch_multi:
                universe_data, validation_issues = fetch_multi_with_issues(
                    cs_universe_tickers, period,
                    start_date=start_date_str, end_date=end_date_str,
                )
            else:
                universe_data = fetch_multi(
                    cs_universe_tickers, period,
                    start_date=start_date_str, end_date=end_date_str,
                )
                validation_issues = {}

        valid_universe: dict[str, pd.DataFrame] = {}
        for ticker, frame in universe_data.items():
            err = validate_ohlcv_bars(frame, ticker)
            if err is not None:
                validation_issues[ticker] = err
                continue
            valid_universe[ticker] = frame
        universe_data = valid_universe

        for msg in validation_issues.values():
            st.warning(msg)

        skipped_tickers = [t for t in cs_universe_tickers if t not in universe_data and t not in validation_issues]
        if not universe_data:
            st.error("Could not fetch data for any stocks.")
            return False

        with st.spinner(f"Preprocessing and ranking {len(universe_data)} stocks cross-sectionally..."):
            preprocessed = preprocess_universe(
                universe_data, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                quality_filter=quality_filter, regime_aware=regime_aware, min_bars=60,
                use_wilder_rsi=use_wilder_rsi,
            )
            rank_df = rank_universe_cross_sectional(
                universe_data, top_n, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                quality_filter=quality_filter, regime_aware=regime_aware,
                preprocessed_universe=preprocessed,
                use_wilder_rsi=use_wilder_rsi,
            )

        if rank_df.empty:
            st.error("Could not compute rankings.")
            return False

        with st.spinner("Constructing portfolio weights..."):
            weights = construct_portfolio_weights(
                rank_df, universe_data, port_method, top_n,
                max_sector_weight=max_sector_pct if max_sector_pct < 1.0 else None,
            )
            port_bt = run_portfolio_backtest(
                universe_data, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                top_n=top_n, method=port_method, rebalance_freq=rebal_freq,
                initial_capital=initial_capital, quality_filter=quality_filter,
                regime_aware=regime_aware, cost_bps=slippage + commission,
                risk_free_rate=risk_free_rate,
                max_sector_weight=max_sector_pct if max_sector_pct < 1.0 else None,
                preprocessed_universe=preprocessed,
                use_wilder_rsi=use_wilder_rsi,
                target_vol=(target_vol if use_vol_sizing else None),
                max_leverage=max_position,
                regime_scale=cs_regime_scale,
                rank_buffer=rank_buffer,
                execution_timing=execution_timing,
                include_nse_charges=include_nse_charges,
            )

        ic_results = None
        if run_ic:
            with st.spinner("Computing rolling Information Coefficient across universe..."):
                ic_results = compute_rolling_ic(
                    universe_data, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                    quality_filter=quality_filter, regime_aware=regime_aware,
                    preprocessed_universe=preprocessed,
                    use_wilder_rsi=use_wilder_rsi,
                )

        ls_result = None
        if run_long_short:
            with st.spinner(f"Running long-short backtest (top {top_n} vs bottom {bottom_n})..."):
                ls_result = run_long_short_backtest(
                    universe_data, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                    top_n, bottom_n, rebal_freq, initial_capital,
                    quality_filter=quality_filter, regime_aware=regime_aware,
                    cost_bps=slippage + commission,
                    short_borrow_bps_pa=short_borrow_bps,
                    rank_buffer=rank_buffer,
                    preprocessed_universe=preprocessed,
                    use_wilder_rsi=use_wilder_rsi,
                )

        run_context = {
            "cs_universe_tickers": list(cs_universe_tickers),
            "top_n": int(top_n),
            "port_method": port_method,
            "period": period,
            "start_date": start_date_str,
            "end_date": end_date_str,
            "ma_fast": int(ma_fast),
            "ma_slow": int(ma_slow),
            "cost_bps": int(slippage) + int(commission),
            "execution_timing": execution_timing,
            "include_nse_charges": include_nse_charges,
            "short_borrow_bps": short_borrow_bps,
            "use_wilder_rsi": bool(use_wilder_rsi),
            "cs_regime_scale": bool(cs_regime_scale),
            "rank_buffer": int(rank_buffer),
        }

        res_payload = {
            "rank_df": rank_df,
            "weights": weights,
            "universe_data": universe_data,
            "mode": "cross_sectional",
            "top_n": top_n,
            "port_method": port_method,
            "ic_results": ic_results,
            "ls_result": ls_result,
            "port_bt": port_bt,
            "initial_capital": initial_capital,
            "skipped_tickers": skipped_tickers,
            "period": period,
            "start_date": start_date_str,
            "end_date": end_date_str,
            "run_context": run_context,
            "loaded_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }
        st.session_state["results_cs_v2"] = res_payload
        st.session_state["results_v2"] = res_payload

    active_res = st.session_state.get("results_cs_v2")
    if active_res is None and st.session_state.get("results_v2", {}).get("mode") == "cross_sectional":
        active_res = st.session_state["results_v2"]
    if active_res is not None:
        st.session_state["results_v2"] = active_res
        _render_cross_sectional_results(
            active_res, initial_capital, risk_free_rate, period, current_params=p,
        )
    return True


def _render_cross_sectional_results(
    res: dict,
    initial_capital: float,
    risk_free_rate: float,
    period: str,
    current_params: dict | None = None,
) -> None:
    rank_df = res["rank_df"]
    weights = res["weights"]
    alloc_capital = res.get("initial_capital", initial_capital)
    skipped = res.get("skipped_tickers", [])
    if skipped:
        st.warning(f"Skipped tickers (insufficient data or fetch failed): {', '.join(skipped)}")

    ctx = res.get("run_context") or {}
    if ctx:
        window_lbl = (
            f"{ctx['start_date']} to {ctx['end_date']}"
            if ctx.get("start_date") and ctx.get("end_date")
            else str(ctx.get("period", period))
        )
        st.caption(
            f"Active Run: {len(ctx.get('cs_universe_tickers', []))} stocks | "
            f"Method: {ctx.get('port_method')} | Top {ctx.get('top_n')} | "
            f"Window: {window_lbl} | MA {ctx.get('ma_fast')}/{ctx.get('ma_slow')} | "
            f"Cost: {ctx.get('cost_bps')} bps"
        )
        st.caption(format_data_freshness(res.get("universe_data"), loaded_at=res.get("loaded_at")))
        trading_dates = {
            ts for df in res.get("universe_data", {}).values() if not df.empty for ts in df.index
        }
        window_warn = short_window_warning(len(trading_dates))
        if window_warn:
            st.warning(window_warn)
        if current_params is not None:
            stale = any([
                list(current_params.get("cs_universe_tickers", [])) != ctx.get("cs_universe_tickers"),
                int(current_params.get("top_n", 0)) != ctx.get("top_n"),
                current_params.get("port_method") != ctx.get("port_method"),
                current_params.get("period") != ctx.get("period"),
                current_params.get("start_date") != ctx.get("start_date"),
                current_params.get("end_date") != ctx.get("end_date"),
                int(current_params.get("ma_fast", 0)) != ctx.get("ma_fast"),
                int(current_params.get("ma_slow", 0)) != ctx.get("ma_slow"),
                int(current_params.get("slippage", 0)) + int(current_params.get("commission", 0)) != ctx.get("cost_bps"),
                bool(current_params.get("cs_regime_scale")) != bool(ctx.get("cs_regime_scale")),
            ])
            if stale:
                st.info("Sidebar settings changed since this run. Click Run Strategy to refresh results.")

    cs_tabs = st.tabs([
        "Universe & Allocation",
        "Weighted Portfolio",
        "IC & Regimes",
        "Long-Short Backtest",
    ])

    with cs_tabs[0]:
        st.markdown('<div class="section-title">Cross-Sectional Universe Ranking</div>', unsafe_allow_html=True)

        st.markdown("""<div class="explain-box">
            <strong>How it works:</strong> Every stock in the universe is scored using the same multi-factor
            model (momentum + mean reversion + volume), with regime and quality adjustments. Stocks are
            ranked by signal strength, and the top N are selected for the portfolio with weights determined
            by your chosen method.
        </div>""", unsafe_allow_html=True)

        sector_options = get_universe_sector_options(rank_df)
        chosen_sector = st.selectbox(
            "Filter by Sector",
            options=sector_options,
            key="w_universe_sector_filter",
        )
        filtered_rank_df = filter_universe_by_sector(rank_df, chosen_sector)

        display_df = filtered_rank_df[[
            "rank", "name", "sector", "price", "signal_strength", "signal",
            "RSI", "volatility", "regime", "vol_regime", "ma_spread",
            "rolling_sharpe", "return_20d",
        ]].copy()
        display_df.columns = [
            "Rank", "Name", "Sector", "Price (₹)", "Signal Score", "Signal",
            "RSI", "Vol (%)", "Trend Regime", "Vol Regime", "MA Spread (%)",
            "Rolling Sharpe", "20d Return (%)",
        ]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            height=460,
            column_config={
                "Rank": st.column_config.NumberColumn(format="%d"),
                "Price (₹)": st.column_config.NumberColumn(format="₹%,.2f"),
                "Signal Score": st.column_config.NumberColumn(
                    format="%.3f",
                    help=FACTOR_TOOLTIPS["signal_score"],
                ),
                "RSI": st.column_config.NumberColumn(format="%.1f"),
                "Vol (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "MA Spread (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "Rolling Sharpe": st.column_config.NumberColumn(format="%.2f"),
                "20d Return (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            },
        )
        st.download_button(
            "Download Universe Rankings CSV",
            data=dataframe_to_safe_csv_bytes(display_df, index=False),
            file_name=safe_filename("universe_rankings.csv"),
            mime="text/csv",
        )

        holdings_count = count_active_holdings(weights)
        holding_word = "holding" if holdings_count == 1 else "holdings"
        st.markdown(
            f'<div class="section-title">Portfolio Allocation ({holdings_count} {holding_word})</div>',
            unsafe_allow_html=True,
        )

        active_weights = {t: w for t, w in (weights or {}).items() if w and w > 0}
        if active_weights:
            weight_df = pd.DataFrame([
                {
                    "Stock": STOCK_UNIVERSE.get(t, t),
                    "Ticker": t.replace(".NS", ""),
                    "Sector": STOCK_SECTORS.get(t, "Other"),
                    "Weight (%)": round(w * 100, 1),
                    "Allocation (₹)": round(w * alloc_capital, 0),
                }
                for t, w in active_weights.items()
            ]).sort_values("Weight (%)", ascending=False)

            wcol1, wcol2 = st.columns([1, 1])
            with wcol1:
                st.dataframe(
                    weight_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Weight (%)": st.column_config.ProgressColumn(
                            "Weight (%)", format="%.1f%%", min_value=0, max_value=100,
                        ),
                        "Allocation (₹)": st.column_config.NumberColumn(format="₹%,.0f"),
                    },
                )
                st.download_button(
                    "Download Portfolio Allocation CSV",
                    data=dataframe_to_safe_csv_bytes(weight_df, index=False),
                    file_name=safe_filename("portfolio_allocation.csv"),
                    mime="text/csv",
                )
                sector_df = (
                    weight_df.groupby("Sector", as_index=False)["Weight (%)"].sum()
                    .sort_values("Weight (%)", ascending=False)
                )
                st.caption("Sector Exposure")
                st.dataframe(
                    sector_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Weight (%)": st.column_config.ProgressColumn(
                            "Weight (%)", format="%.1f%%", min_value=0, max_value=100,
                        ),
                    },
                )
            with wcol2:
                fig = go.Figure(go.Pie(
                    labels=weight_df["Ticker"], values=weight_df["Weight (%)"],
                    hole=0.55, marker=dict(
                        colors=[
                            "#00e88f", "#5b7fff", "#a855f7", "#ffb347", "#ff4757",
                            "#00b4d8", "#e8e8ef", "#6b6b80", "#f72585", "#4cc9f0",
                        ],
                    ),
                    textfont=dict(family="JetBrains Mono", size=11),
                ))
                fig.update_layout(
                    **CHART_LAYOUT, height=350, title=f"Portfolio Weights ({res['port_method']})",
                    showlegend=True,
                )
                st.plotly_chart(fig, use_container_width=True)

            if len(active_weights) >= 2 and res.get("universe_data"):
                st.plotly_chart(
                    plot_holdings_correlation(res["universe_data"], list(active_weights.keys())),
                    use_container_width=True,
                )
        else:
            st.info(empty_filter_guidance())

    with cs_tabs[1]:
        port_bt = res.get("port_bt")
        if port_bt and "error" not in port_bt:
            pm = dict(port_bt.get("metrics", {}))
            nifty_bench = None
            nifty_df = fetch_data(
                BENCHMARK_TICKER,
                res.get("period", period),
                start_date=res.get("start_date"),
                end_date=res.get("end_date"),
            )
            bench_err = nifty_df.attrs.get("validation_error")
            if bench_err:
                st.warning(f"Benchmark data skipped: {bench_err}")
            elif not nifty_df.empty:
                common_idx = port_bt["equity"].index.intersection(nifty_df.index)
                if len(common_idx) > 10:
                    nifty_slice = nifty_df.loc[common_idx, "Close"].copy()
                    nifty_bench = nifty_slice / nifty_slice.iloc[0] * alloc_capital
                    pm = compute_metrics(
                        port_bt["equity"].loc[common_idx],
                        initial_capital=alloc_capital,
                        benchmark_returns=nifty_bench.pct_change().dropna(),
                        risk_free_rate=risk_free_rate,
                    )
            st.markdown(
                f'<div class="section-title">Historical Weighted Portfolio Backtest ({holdings_count} {holding_word})</div>',
                unsafe_allow_html=True,
            )
            p_ret = pm.get("Total Return (%)", 0)
            p_sh = pm.get("Sharpe Ratio", 0)
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                cls = "metric-positive" if p_ret >= 0 else "metric-negative"
                st.markdown(render_metric_card("Portfolio Return", f"{p_ret:+.1f}%", cls), unsafe_allow_html=True)
            with p2:
                cls = "metric-positive" if p_sh >= 1 else ("metric-neutral" if p_sh >= 0.5 else "metric-negative")
                st.markdown(render_metric_card("Portfolio Sharpe", f"{p_sh:.2f}", cls), unsafe_allow_html=True)
            with p3:
                st.markdown(render_metric_card("Portfolio Max DD", f"{pm.get('Max Drawdown (%)', 0):.1f}%", "metric-negative"), unsafe_allow_html=True)
            with p4:
                st.markdown(render_metric_card("Rebalances", f"{port_bt.get('n_rebalances', 0)}", "metric-neutral"), unsafe_allow_html=True)

            pr1, pr2, pr3, pr4 = st.columns(4)
            with pr1:
                st.markdown(render_metric_card("VaR (95% / 1d)", f"{pm.get('VaR (95%) (%)', 0):+.2f}%", "metric-negative"), unsafe_allow_html=True)
            with pr2:
                st.markdown(render_metric_card("CVaR (95% / 1d)", f"{pm.get('CVaR (95%) (%)', 0):+.2f}%", "metric-negative"), unsafe_allow_html=True)
            with pr3:
                st.markdown(render_metric_card("Avg Exposure", f"{port_bt.get('avg_exposure_pct', 100.0):.1f}%", "metric-neutral"), unsafe_allow_html=True)
            with pr4:
                st.markdown(render_metric_card("Max DD Days", f"{pm.get('Max Drawdown Days', 0)}", "metric-neutral"), unsafe_allow_html=True)

            if "Alpha (ann.)" in pm:
                pb1, pb2, pb3, _ = st.columns(4)
                with pb1:
                    st.markdown(render_metric_card("Beta vs Nifty 50", f"{pm.get('Beta', 0):.2f}", "metric-neutral"), unsafe_allow_html=True)
                with pb2:
                    p_alpha = pm.get("Alpha (ann.)", 0)
                    cls = "metric-positive" if p_alpha >= 0 else "metric-negative"
                    st.markdown(render_metric_card("Alpha vs Nifty 50", f"{p_alpha:+.2f}%", cls), unsafe_allow_html=True)
                with pb3:
                    st.markdown(render_metric_card("Info Ratio", f"{pm.get('Information Ratio', 0):.2f}", "metric-neutral"), unsafe_allow_html=True)

            ew_equity = None
            u_data = res.get("universe_data") or {}
            if u_data:
                ew_mat = pd.DataFrame({
                    t: df["Close"].pct_change()
                    for t, df in u_data.items() if "Close" in df.columns
                }).reindex(port_bt["equity"].index)
                if not ew_mat.empty:
                    ew_rets = ew_mat.mean(axis=1).fillna(0.0)
                    ew_equity = alloc_capital * (1.0 + ew_rets).cumprod()

            peq_col, pdd_col = st.columns([1, 1])
            with peq_col:
                st.plotly_chart(
                    plot_equity_curve(
                        port_bt["equity"],
                        nifty_bench,
                        baseline_equity=ew_equity,
                        baseline_label="Universe Equal-Weight",
                    ),
                    use_container_width=True,
                )
            with pdd_col:
                st.plotly_chart(plot_drawdown(port_bt["equity"]), use_container_width=True)
            st.plotly_chart(plot_monthly_returns(port_bt["equity"]), use_container_width=True)
            if len(port_bt["returns"]) >= 25:
                roll_win = 60 if len(port_bt["returns"]) >= 65 else 20
                bench_rets = nifty_bench.pct_change().dropna() if nifty_bench is not None else None
                st.plotly_chart(plot_rolling_risk(port_bt["returns"], bench_rets, window=roll_win), use_container_width=True)
            port_dd_episodes = compute_top_drawdowns(port_bt["equity"], top_k=5)
            if not port_dd_episodes.empty:
                st.markdown("##### Top Portfolio Drawdown Episodes")
                st.dataframe(
                    port_dd_episodes,
                    use_container_width=True,
                    hide_index=True,
                    column_config={"Depth (%)": st.column_config.NumberColumn(format="%.2f%%")},
                )
                st.download_button(
                    "Download Portfolio Top Drawdowns CSV",
                    data=dataframe_to_safe_csv_bytes(port_dd_episodes, index=False),
                    file_name=safe_filename("portfolio_top_drawdowns.csv"),
                    mime="text/csv",
                )
            port_eq_export = pd.DataFrame({
                "equity": port_bt["equity"],
                "daily_return_pct": port_bt["returns"] * 100.0,
            })
            port_eq_export.index.name = "date"
            st.download_button(
                "Export Portfolio Equity Curve (CSV)",
                data=dataframe_to_safe_csv_bytes(port_eq_export),
                file_name=safe_filename("portfolio_equity_curve.csv"),
                mime="text/csv",
            )
            if port_bt.get("rebalance_log"):
                with st.expander("Portfolio Rebalance History"):
                    port_rebal_df = pd.DataFrame(port_bt["rebalance_log"])
                    st.dataframe(port_rebal_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Export Portfolio Rebalance Log (CSV)",
                        data=dataframe_to_safe_csv_bytes(port_rebal_df, index=False),
                        file_name=safe_filename("portfolio_rebalance_log.csv"),
                        mime="text/csv",
                    )
        else:
            err = port_bt.get("error") if isinstance(port_bt, dict) else "No portfolio backtest data."
            st.warning(f"Weighted Portfolio Backtest: {err}")

    with cs_tabs[2]:
        st.markdown('<div class="section-title">Universe Regime Summary</div>', unsafe_allow_html=True)
        regime_summary = rank_df["regime"].value_counts()
        rc1, rc2, rc3, rc4 = st.columns(4)
        with rc1:
            st.markdown(render_metric_card("Bull Stocks", f"{int(regime_summary.get('bull', 0))}", "metric-positive"), unsafe_allow_html=True)
        with rc2:
            st.markdown(render_metric_card("Neutral Stocks", f"{int(regime_summary.get('neutral', 0))}", "metric-neutral"), unsafe_allow_html=True)
        with rc3:
            st.markdown(render_metric_card("Bear Stocks", f"{int(regime_summary.get('bear', 0))}", "metric-negative"), unsafe_allow_html=True)
        with rc4:
            st.markdown(render_metric_card("Avg Signal Strength", f"{rank_df['signal_strength'].mean():.3f}", "metric-highlight"), unsafe_allow_html=True)

        ic_results = res.get("ic_results")
        if ic_results and "error" not in ic_results:
            st.markdown('<div class="section-title">Information Coefficient Analysis</div>', unsafe_allow_html=True)

            st.markdown("""<div class="explain-box-purple">
                <strong>What IC Tells You:</strong> The Information Coefficient is the rank correlation between
                your signal scores today and actual forward returns. IC > 0.05 with t-stat > 2.0 indicates
                a statistically exploitable signal. IC > 0.10 is exceptional for daily equity signals.
                This is the single most important metric for evaluating signal quality.
            </div>""", unsafe_allow_html=True)

            ic_cols = st.columns(len(ic_results))
            for idx, (horizon, data) in enumerate(ic_results.items()):
                with ic_cols[idx]:
                    sig_icon = "PASS" if data["is_significant"] else "FAIL"
                    cls = "metric-positive" if data["is_significant"] else "metric-negative"
                    st.markdown(render_metric_card(
                        f"{horizon} IC",
                        f"{data['avg_ic']:.4f}",
                        cls,
                    ), unsafe_allow_html=True)
                    st.caption(f"t = {data['t_stat']:.1f} | Hit rate: {data['hit_rate']:.0f}% | {sig_icon}")

            st.plotly_chart(plot_rolling_ic(ic_results), use_container_width=True)

            any_sig = any(d["is_significant"] for d in ic_results.values())
            if any_sig:
                sig_horizons = [k for k, v in ic_results.items() if v["is_significant"]]
                st.markdown(f"""<div class="stat-sig" style="color:#00e88f;">
                    SIGNAL HAS PREDICTIVE POWER at {', '.join(sig_horizons)} horizons (t > 2.0)
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""<div class="stat-insig" style="color:#ff4757;">
                    SIGNAL DOES NOT SHOW SIGNIFICANT PREDICTIVE POWER (all t-stats < 2.0).
                    The cross-sectional signal may not contain exploitable information.
                </div>""", unsafe_allow_html=True)
        elif ic_results and "error" in ic_results:
            st.markdown('<div class="section-title">Information Coefficient</div>', unsafe_allow_html=True)
            st.warning(f"IC Analysis: {ic_results['error']}")
        else:
            st.info("Enable Information Coefficient Analysis in the sidebar to compute rolling IC.")

    with cs_tabs[3]:
        ls_result = res.get("ls_result")
        if ls_result and "error" not in ls_result:
            st.markdown('<div class="section-title">Long-Short Backtest</div>', unsafe_allow_html=True)

            st.markdown("""<div class="explain-box">
                <strong>Why Long-Short Matters:</strong> A long-only backtest conflates signal quality with
                market direction. The long-short test goes long top-ranked stocks and short bottom-ranked stocks,
                creating a dollar-neutral portfolio. If this generates positive returns, your signal has real
                cross-sectional predictive power independent of market beta.
            </div>""", unsafe_allow_html=True)

            ls1, ls2, ls3, ls4 = st.columns(4)
            with ls1:
                cls = "metric-positive" if ls_result["sharpe"] > 0 else "metric-negative"
                st.markdown(render_metric_card("L/S Sharpe", f"{ls_result['sharpe']:.2f}", cls), unsafe_allow_html=True)
            with ls2:
                cls = "metric-positive" if ls_result["total_return"] > 0 else "metric-negative"
                st.markdown(render_metric_card("L/S Total Return", f"{ls_result['total_return']:+.1f}%", cls), unsafe_allow_html=True)
            with ls3:
                cls = "metric-positive" if ls_result["cagr"] > 0 else "metric-negative"
                st.markdown(render_metric_card("L/S CAGR", f"{ls_result['cagr']:+.1f}%", cls), unsafe_allow_html=True)
            with ls4:
                st.markdown(render_metric_card("L/S Max DD", f"{ls_result['max_dd']:.1f}%", "metric-negative"), unsafe_allow_html=True)

            ls_metrics = ls_result.get("metrics", {})
            ls5, ls6, ls7, ls8 = st.columns(4)
            with ls5:
                st.markdown(render_metric_card("L/S Sortino", f"{ls_metrics.get('Sortino Ratio', 0):.2f}", "metric-neutral"), unsafe_allow_html=True)
            with ls6:
                st.markdown(render_metric_card("L/S Calmar", f"{ls_metrics.get('Calmar Ratio', 0):.2f}", "metric-neutral"), unsafe_allow_html=True)
            with ls7:
                st.markdown(render_metric_card("VaR (95% / 1d)", f"{ls_metrics.get('VaR (95%) (%)', 0):+.2f}%", "metric-negative"), unsafe_allow_html=True)
            with ls8:
                st.markdown(render_metric_card("CVaR (95% / 1d)", f"{ls_metrics.get('CVaR (95%) (%)', 0):+.2f}%", "metric-negative"), unsafe_allow_html=True)

            ls9, ls10, ls11, _ = st.columns(4)
            with ls9:
                st.markdown(render_metric_card("Avg Daily L/S", f"{ls_result['avg_daily_ls_return']:.1f} bps", "metric-neutral"), unsafe_allow_html=True)
            with ls10:
                st.markdown(render_metric_card("Max DD Days", f"{ls_metrics.get('Max Drawdown Days', 0)}", "metric-neutral"), unsafe_allow_html=True)
            with ls11:
                st.markdown(render_metric_card("Rebalances", f"{ls_result['n_rebalances']}", "metric-neutral"), unsafe_allow_html=True)

            st.plotly_chart(plot_long_short_equity(ls_result), use_container_width=True)
            st.plotly_chart(plot_ls_monthly_returns(ls_result["ls_returns"]), use_container_width=True)

            if ls_result["sharpe"] > 0.5:
                st.markdown("""<div class="stat-sig" style="color:#00e88f;">
                    LONG-SHORT PORTFOLIO SHOWS POSITIVE RISK-ADJUSTED RETURNS — signal has cross-sectional predictive power.
                </div>""", unsafe_allow_html=True)
            elif ls_result["sharpe"] > 0:
                st.markdown("""<div class="explain-box">
                    Long-short returns are positive but modest. Signal may have weak cross-sectional power
                    or may require cost optimization and better execution to be viable.
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""<div class="stat-insig" style="color:#ff4757;">
                    LONG-SHORT PORTFOLIO IS NEGATIVE — the signal does not reliably distinguish winners
                    from losers cross-sectionally. Consider alternative features or construction.
                </div>""", unsafe_allow_html=True)

            with st.expander("Rebalance Log (click to expand)"):
                rebal_df = pd.DataFrame(ls_result["rebalance_log"])
                rebal_df["longs"] = rebal_df["longs"].apply(lambda x: ", ".join(x))
                rebal_df["shorts"] = rebal_df["shorts"].apply(lambda x: ", ".join(x))
                st.dataframe(rebal_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Rebalance Log CSV",
                    data=dataframe_to_safe_csv_bytes(rebal_df, index=False),
                    file_name=safe_filename("long_short_rebalance_log.csv"),
                    mime="text/csv",
                )
        elif ls_result and "error" in ls_result:
            st.markdown('<div class="section-title">Long-Short Backtest</div>', unsafe_allow_html=True)
            st.warning(f"Long-Short: {ls_result['error']}")
        else:
            st.info("Enable Long-Short Backtest in the sidebar to simulate market-neutral returns.")
# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Cross-Sectional portfolio construction and analytics dashboard view."""

from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from charts import (
    CHART_LAYOUT,
    plot_drawdown,
    plot_equity_curve,
    plot_holdings_correlation,
    plot_long_short_equity,
    plot_ls_monthly_returns,
    plot_monthly_returns,
    plot_rolling_ic,
    plot_rolling_risk,
)
from quantv2.data.data_layer import (
    fetch_data,
    fetch_multi,
    fetch_multi_with_issues,
    validate_ohlcv_bars,
)
from quantv2.data.data_layer import (
    fetch_multi as _default_fetch_multi,
)
from quantv2.core.quant_engine import (
    BENCHMARK_TICKER,
    STOCK_SECTORS,
    STOCK_UNIVERSE,
    compute_metrics,
    compute_rolling_ic,
    compute_top_drawdowns,
    construct_portfolio_weights,
    preprocess_universe,
    rank_universe_cross_sectional,
    run_long_short_backtest,
    run_portfolio_backtest,
)
from quantv2.ui.views.helpers import (
    FACTOR_TOOLTIPS,
    count_active_holdings,
    dataframe_to_safe_csv_bytes,
    empty_filter_guidance,
    format_data_freshness,
    render_metric_card,
    safe_filename,
    short_window_warning,
)
from quantv2.core.workload_limits import (
    WorkloadLimitError,
    validate_date_range,
    validate_series_rows,
    validate_ticker_count,
)


def get_universe_sector_options(rank_df: pd.DataFrame) -> list[str]:
    """Build sorted sector filter options from universe table rows, including 'All Sectors'."""
    if rank_df.empty or "sector" not in rank_df.columns:
        return ["All Sectors"]
    sectors = {
        str(val).strip() or "Other"
        for val in rank_df["sector"].fillna("Other").tolist()
    }
    return ["All Sectors"] + sorted(sectors)


def filter_universe_by_sector(rank_df: pd.DataFrame, selected_sector: str) -> pd.DataFrame:
    """Return universe rows matching selected_sector, or all rows when 'All Sectors' is chosen."""
    if not selected_sector or selected_sector == "All Sectors" or "sector" not in rank_df.columns:
        return rank_df
    normalized = rank_df["sector"].fillna("Other").astype(str).str.strip().replace("", "Other")
    return rank_df[normalized == selected_sector].copy()


def handle_cross_sectional_mode(
    p: dict,
    run_btn: bool,
    initial_capital: float,
    risk_free_rate: float,
    period: str,
) -> bool:
    """Execute Cross-Sectional universe analytics on run and render stored results.

    Returns False if execution halted early due to a validation/data error.
    """
    if run_btn:
        cs_universe_tickers = p["cs_universe_tickers"]
        period = p["period"]
        start_date_str = p["start_date"]
        end_date_str = p["end_date"]
        top_n = p["top_n"]
        port_method = p["port_method"]
        max_sector_pct = p["max_sector_pct"]
        rank_buffer = p["rank_buffer"]
        run_long_short = p["run_long_short"]
        bottom_n = p["bottom_n"]
        rebal_freq = p["rebal_freq"]
        short_borrow_bps = float(p.get("short_borrow_bps", 100.0))
        run_ic = p["run_ic"]
        cs_regime_scale = p["cs_regime_scale"]
        use_vol_sizing = p["use_vol_sizing"]
        target_vol = p["target_vol"]
        max_position = p["max_position"]
        ma_fast = p["ma_fast"]
        ma_slow = p["ma_slow"]
        wt_mom = p["wt_mom"]
        wt_mr = p["wt_mr"]
        wt_vol = p["wt_vol"]
        regime_aware = p["regime_aware"]
        quality_filter = p["quality_filter"]
        initial_capital = p["initial_capital"]
        slippage = p["slippage"]
        commission = p["commission"]
        execution_timing = str(p.get("execution_timing", "next_open"))
        include_nse_charges = bool(p.get("include_nse_charges", False))
        risk_free_rate = p["risk_free_rate"]
        use_wilder_rsi = p["use_wilder_rsi"]

        if start_date_str and end_date_str and start_date_str >= end_date_str:
            st.error("Custom Start Date must be earlier than End Date.")
            return False
        if int(ma_fast) >= int(ma_slow):
            st.error("Fast MA must be strictly smaller than Slow MA.")
            return False

        if not cs_universe_tickers:
            st.error("Please select or enter at least one ticker for Cross-Sectional mode.")
            return False
        try:
            validate_ticker_count(cs_universe_tickers, context="Cross-Sectional universe")
            validate_date_range(start_date_str, end_date_str)
        except WorkloadLimitError as exc:
            st.error(str(exc))
            return False

        with st.spinner("Fetching data for entire universe..."):
            try:
                if fetch_multi is _default_fetch_multi:
                    universe_data, validation_issues = fetch_multi_with_issues(
                        cs_universe_tickers, period,
                        start_date=start_date_str, end_date=end_date_str,
                    )
                else:
                    universe_data = fetch_multi(
                        cs_universe_tickers, period,
                        start_date=start_date_str, end_date=end_date_str,
                    )
                    validation_issues = {}
            except WorkloadLimitError as exc:
                st.error(str(exc))
                return False

        valid_universe: dict[str, pd.DataFrame] = {}
        for ticker, frame in universe_data.items():
            err = validate_ohlcv_bars(frame, ticker)
            if err is not None:
                validation_issues[ticker] = err
                continue
            try:
                validate_series_rows(frame, ticker=ticker)
            except WorkloadLimitError as exc:
                st.error(str(exc))
                return False
            valid_universe[ticker] = frame
        universe_data = valid_universe

        for msg in validation_issues.values():
            st.warning(msg)

        skipped_tickers = [t for t in cs_universe_tickers if t not in universe_data and t not in validation_issues]
        if not universe_data:
            st.error("Could not fetch data for any stocks.")
            return False

        with st.spinner(f"Preprocessing and ranking {len(universe_data)} stocks cross-sectionally..."):
            preprocessed = preprocess_universe(
                universe_data, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                quality_filter=quality_filter, regime_aware=regime_aware, min_bars=60,
                use_wilder_rsi=use_wilder_rsi,
            )
            rank_df = rank_universe_cross_sectional(
                universe_data, top_n, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                quality_filter=quality_filter, regime_aware=regime_aware,
                preprocessed_universe=preprocessed,
                use_wilder_rsi=use_wilder_rsi,
            )

        if rank_df.empty:
            st.error("Could not compute rankings.")
            return False

        with st.spinner("Constructing portfolio weights..."):
            weights = construct_portfolio_weights(
                rank_df, universe_data, port_method, top_n,
                max_sector_weight=max_sector_pct if max_sector_pct < 1.0 else None,
            )
            port_bt = run_portfolio_backtest(
                universe_data, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                top_n=top_n, method=port_method, rebalance_freq=rebal_freq,
                initial_capital=initial_capital, quality_filter=quality_filter,
                regime_aware=regime_aware, cost_bps=slippage + commission,
                risk_free_rate=risk_free_rate,
                max_sector_weight=max_sector_pct if max_sector_pct < 1.0 else None,
                preprocessed_universe=preprocessed,
                use_wilder_rsi=use_wilder_rsi,
                target_vol=(target_vol if use_vol_sizing else None),
                max_leverage=max_position,
                regime_scale=cs_regime_scale,
                rank_buffer=rank_buffer,
                execution_timing=execution_timing,
                include_nse_charges=include_nse_charges,
            )

        ic_results = None
        if run_ic:
            with st.spinner("Computing rolling Information Coefficient across universe..."):
                ic_results = compute_rolling_ic(
                    universe_data, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                    quality_filter=quality_filter, regime_aware=regime_aware,
                    preprocessed_universe=preprocessed,
                    use_wilder_rsi=use_wilder_rsi,
                )

        ls_result = None
        if run_long_short:
            with st.spinner(f"Running long-short backtest (top {top_n} vs bottom {bottom_n})..."):
                ls_result = run_long_short_backtest(
                    universe_data, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                    top_n, bottom_n, rebal_freq, initial_capital,
                    quality_filter=quality_filter, regime_aware=regime_aware,
                    cost_bps=slippage + commission,
                    short_borrow_bps_pa=short_borrow_bps,
                    rank_buffer=rank_buffer,
                    preprocessed_universe=preprocessed,
                    use_wilder_rsi=use_wilder_rsi,
                )

        run_context = {
            "cs_universe_tickers": list(cs_universe_tickers),
            "top_n": int(top_n),
            "port_method": port_method,
            "period": period,
            "start_date": start_date_str,
            "end_date": end_date_str,
            "ma_fast": int(ma_fast),
            "ma_slow": int(ma_slow),
            "cost_bps": int(slippage) + int(commission),
            "execution_timing": execution_timing,
            "include_nse_charges": include_nse_charges,
            "short_borrow_bps": short_borrow_bps,
            "use_wilder_rsi": bool(use_wilder_rsi),
            "cs_regime_scale": bool(cs_regime_scale),
            "rank_buffer": int(rank_buffer),
        }

        res_payload = {
            "rank_df": rank_df,
            "weights": weights,
            "universe_data": universe_data,
            "mode": "cross_sectional",
            "top_n": top_n,
            "port_method": port_method,
            "ic_results": ic_results,
            "ls_result": ls_result,
            "port_bt": port_bt,
            "initial_capital": initial_capital,
            "skipped_tickers": skipped_tickers,
            "period": period,
            "start_date": start_date_str,
            "end_date": end_date_str,
            "run_context": run_context,
            "loaded_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }
        st.session_state["results_cs_v2"] = res_payload
        st.session_state["results_v2"] = res_payload

    active_res = st.session_state.get("results_cs_v2")
    if active_res is None and st.session_state.get("results_v2", {}).get("mode") == "cross_sectional":
        active_res = st.session_state["results_v2"]
    if active_res is not None:
        st.session_state["results_v2"] = active_res
        _render_cross_sectional_results(
            active_res, initial_capital, risk_free_rate, period, current_params=p,
        )
    return True


def _render_cross_sectional_results(
    res: dict,
    initial_capital: float,
    risk_free_rate: float,
    period: str,
    current_params: dict | None = None,
) -> None:
    rank_df = res["rank_df"]
    weights = res["weights"]
    alloc_capital = res.get("initial_capital", initial_capital)
    skipped = res.get("skipped_tickers", [])
    if skipped:
        st.warning(f"Skipped tickers (insufficient data or fetch failed): {', '.join(skipped)}")

    ctx = res.get("run_context") or {}
    if ctx:
        window_lbl = (
            f"{ctx['start_date']} to {ctx['end_date']}"
            if ctx.get("start_date") and ctx.get("end_date")
            else str(ctx.get("period", period))
        )
        st.caption(
            f"Active Run: {len(ctx.get('cs_universe_tickers', []))} stocks | "
            f"Method: {ctx.get('port_method')} | Top {ctx.get('top_n')} | "
            f"Window: {window_lbl} | MA {ctx.get('ma_fast')}/{ctx.get('ma_slow')} | "
            f"Cost: {ctx.get('cost_bps')} bps"
        )
        st.caption(format_data_freshness(res.get("universe_data"), loaded_at=res.get("loaded_at")))
        trading_dates = {
            ts for df in res.get("universe_data", {}).values() if not df.empty for ts in df.index
        }
        window_warn = short_window_warning(len(trading_dates))
        if window_warn:
            st.warning(window_warn)
        if current_params is not None:
            stale = any([
                list(current_params.get("cs_universe_tickers", [])) != ctx.get("cs_universe_tickers"),
                int(current_params.get("top_n", 0)) != ctx.get("top_n"),
                current_params.get("port_method") != ctx.get("port_method"),
                current_params.get("period") != ctx.get("period"),
                current_params.get("start_date") != ctx.get("start_date"),
                current_params.get("end_date") != ctx.get("end_date"),
                int(current_params.get("ma_fast", 0)) != ctx.get("ma_fast"),
                int(current_params.get("ma_slow", 0)) != ctx.get("ma_slow"),
                int(current_params.get("slippage", 0)) + int(current_params.get("commission", 0)) != ctx.get("cost_bps"),
                bool(current_params.get("cs_regime_scale")) != bool(ctx.get("cs_regime_scale")),
            ])
            if stale:
                st.info("Sidebar settings changed since this run. Click Run Strategy to refresh results.")

    cs_tabs = st.tabs([
        "Universe & Allocation",
        "Weighted Portfolio",
        "IC & Regimes",
        "Long-Short Backtest",
    ])

    with cs_tabs[0]:
        st.markdown('<div class="section-title">Cross-Sectional Universe Ranking</div>', unsafe_allow_html=True)

        st.markdown("""<div class="explain-box">
            <strong>How it works:</strong> Every stock in the universe is scored using the same multi-factor
            model (momentum + mean reversion + volume), with regime and quality adjustments. Stocks are
            ranked by signal strength, and the top N are selected for the portfolio with weights determined
            by your chosen method.
        </div>""", unsafe_allow_html=True)

        sector_options = get_universe_sector_options(rank_df)
        chosen_sector = st.selectbox(
            "Filter by Sector",
            options=sector_options,
            key="w_universe_sector_filter",
        )
        filtered_rank_df = filter_universe_by_sector(rank_df, chosen_sector)

        display_df = filtered_rank_df[[
            "rank", "name", "sector", "price", "signal_strength", "signal",
            "RSI", "volatility", "regime", "vol_regime", "ma_spread",
            "rolling_sharpe", "return_20d",
        ]].copy()
        display_df.columns = [
            "Rank", "Name", "Sector", "Price (₹)", "Signal Score", "Signal",
            "RSI", "Vol (%)", "Trend Regime", "Vol Regime", "MA Spread (%)",
            "Rolling Sharpe", "20d Return (%)",
        ]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            height=460,
            column_config={
                "Rank": st.column_config.NumberColumn(format="%d"),
                "Price (₹)": st.column_config.NumberColumn(format="₹%,.2f"),
                "Signal Score": st.column_config.NumberColumn(
                    format="%.3f",
                    help=FACTOR_TOOLTIPS["signal_score"],
                ),
                "RSI": st.column_config.NumberColumn(format="%.1f"),
                "Vol (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "MA Spread (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "Rolling Sharpe": st.column_config.NumberColumn(format="%.2f"),
                "20d Return (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            },
        )
        st.download_button(
            "Download Universe Rankings CSV",
            data=dataframe_to_safe_csv_bytes(display_df, index=False),
            file_name=safe_filename("universe_rankings.csv"),
            mime="text/csv",
        )

        holdings_count = count_active_holdings(weights)
        holding_word = "holding" if holdings_count == 1 else "holdings"
        st.markdown(
            f'<div class="section-title">Portfolio Allocation ({holdings_count} {holding_word})</div>',
            unsafe_allow_html=True,
        )

        active_weights = {t: w for t, w in (weights or {}).items() if w and w > 0}
        if active_weights:
            weight_df = pd.DataFrame([
                {
                    "Stock": STOCK_UNIVERSE.get(t, t),
                    "Ticker": t.replace(".NS", ""),
                    "Sector": STOCK_SECTORS.get(t, "Other"),
                    "Weight (%)": round(w * 100, 1),
                    "Allocation (₹)": round(w * alloc_capital, 0),
                }
                for t, w in active_weights.items()
            ]).sort_values("Weight (%)", ascending=False)

            wcol1, wcol2 = st.columns([1, 1])
            with wcol1:
                st.dataframe(
                    weight_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Weight (%)": st.column_config.ProgressColumn(
                            "Weight (%)", format="%.1f%%", min_value=0, max_value=100,
                        ),
                        "Allocation (₹)": st.column_config.NumberColumn(format="₹%,.0f"),
                    },
                )
                st.download_button(
                    "Download Portfolio Allocation CSV",
                    data=dataframe_to_safe_csv_bytes(weight_df, index=False),
                    file_name=safe_filename("portfolio_allocation.csv"),
                    mime="text/csv",
                )
                sector_df = (
                    weight_df.groupby("Sector", as_index=False)["Weight (%)"].sum()
                    .sort_values("Weight (%)", ascending=False)
                )
                st.caption("Sector Exposure")
                st.dataframe(
                    sector_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Weight (%)": st.column_config.ProgressColumn(
                            "Weight (%)", format="%.1f%%", min_value=0, max_value=100,
                        ),
                    },
                )
            with wcol2:
                fig = go.Figure(go.Pie(
                    labels=weight_df["Ticker"], values=weight_df["Weight (%)"],
                    hole=0.55, marker=dict(
                        colors=[
                            "#00e88f", "#5b7fff", "#a855f7", "#ffb347", "#ff4757",
                            "#00b4d8", "#e8e8ef", "#6b6b80", "#f72585", "#4cc9f0",
                        ],
                    ),
                    textfont=dict(family="JetBrains Mono", size=11),
                ))
                fig.update_layout(
                    **CHART_LAYOUT, height=350, title=f"Portfolio Weights ({res['port_method']})",
                    showlegend=True,
                )
                st.plotly_chart(fig, use_container_width=True)

            if len(active_weights) >= 2 and res.get("universe_data"):
                st.plotly_chart(
                    plot_holdings_correlation(res["universe_data"], list(active_weights.keys())),
                    use_container_width=True,
                )
        else:
            st.info(empty_filter_guidance())

    with cs_tabs[1]:
        port_bt = res.get("port_bt")
        if port_bt and "error" not in port_bt:
            pm = dict(port_bt.get("metrics", {}))
            nifty_bench = None
            nifty_df = fetch_data(
                BENCHMARK_TICKER,
                res.get("period", period),
                start_date=res.get("start_date"),
                end_date=res.get("end_date"),
            )
            bench_err = nifty_df.attrs.get("validation_error")
            if bench_err:
                st.warning(f"Benchmark data skipped: {bench_err}")
            elif not nifty_df.empty:
                common_idx = port_bt["equity"].index.intersection(nifty_df.index)
                if len(common_idx) > 10:
                    nifty_slice = nifty_df.loc[common_idx, "Close"].copy()
                    nifty_bench = nifty_slice / nifty_slice.iloc[0] * alloc_capital
                    pm = compute_metrics(
                        port_bt["equity"].loc[common_idx],
                        initial_capital=alloc_capital,
                        benchmark_returns=nifty_bench.pct_change().dropna(),
                        risk_free_rate=risk_free_rate,
                    )
            st.markdown(
                f'<div class="section-title">Historical Weighted Portfolio Backtest ({holdings_count} {holding_word})</div>',
                unsafe_allow_html=True,
            )
            p_ret = pm.get("Total Return (%)", 0)
            p_sh = pm.get("Sharpe Ratio", 0)
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                cls = "metric-positive" if p_ret >= 0 else "metric-negative"
                st.markdown(render_metric_card("Portfolio Return", f"{p_ret:+.1f}%", cls), unsafe_allow_html=True)
            with p2:
                cls = "metric-positive" if p_sh >= 1 else ("metric-neutral" if p_sh >= 0.5 else "metric-negative")
                st.markdown(render_metric_card("Portfolio Sharpe", f"{p_sh:.2f}", cls), unsafe_allow_html=True)
            with p3:
                st.markdown(render_metric_card("Portfolio Max DD", f"{pm.get('Max Drawdown (%)', 0):.1f}%", "metric-negative"), unsafe_allow_html=True)
            with p4:
                st.markdown(render_metric_card("Rebalances", f"{port_bt.get('n_rebalances', 0)}", "metric-neutral"), unsafe_allow_html=True)

            pr1, pr2, pr3, pr4 = st.columns(4)
            with pr1:
                st.markdown(render_metric_card("VaR (95% / 1d)", f"{pm.get('VaR (95%) (%)', 0):+.2f}%", "metric-negative"), unsafe_allow_html=True)
            with pr2:
                st.markdown(render_metric_card("CVaR (95% / 1d)", f"{pm.get('CVaR (95%) (%)', 0):+.2f}%", "metric-negative"), unsafe_allow_html=True)
            with pr3:
                st.markdown(render_metric_card("Avg Exposure", f"{port_bt.get('avg_exposure_pct', 100.0):.1f}%", "metric-neutral"), unsafe_allow_html=True)
            with pr4:
                st.markdown(render_metric_card("Max DD Days", f"{pm.get('Max Drawdown Days', 0)}", "metric-neutral"), unsafe_allow_html=True)

            if "Alpha (ann.)" in pm:
                pb1, pb2, pb3, _ = st.columns(4)
                with pb1:
                    st.markdown(render_metric_card("Beta vs Nifty 50", f"{pm.get('Beta', 0):.2f}", "metric-neutral"), unsafe_allow_html=True)
                with pb2:
                    p_alpha = pm.get("Alpha (ann.)", 0)
                    cls = "metric-positive" if p_alpha >= 0 else "metric-negative"
                    st.markdown(render_metric_card("Alpha vs Nifty 50", f"{p_alpha:+.2f}%", cls), unsafe_allow_html=True)
                with pb3:
                    st.markdown(render_metric_card("Info Ratio", f"{pm.get('Information Ratio', 0):.2f}", "metric-neutral"), unsafe_allow_html=True)

            ew_equity = None
            u_data = res.get("universe_data") or {}
            if u_data:
                ew_mat = pd.DataFrame({
                    t: df["Close"].pct_change()
                    for t, df in u_data.items() if "Close" in df.columns
                }).reindex(port_bt["equity"].index)
                if not ew_mat.empty:
                    ew_rets = ew_mat.mean(axis=1).fillna(0.0)
                    ew_equity = alloc_capital * (1.0 + ew_rets).cumprod()

            peq_col, pdd_col = st.columns([1, 1])
            with peq_col:
                st.plotly_chart(
                    plot_equity_curve(
                        port_bt["equity"],
                        nifty_bench,
                        baseline_equity=ew_equity,
                        baseline_label="Universe Equal-Weight",
                    ),
                    use_container_width=True,
                )
            with pdd_col:
                st.plotly_chart(plot_drawdown(port_bt["equity"]), use_container_width=True)
            st.plotly_chart(plot_monthly_returns(port_bt["equity"]), use_container_width=True)
            if len(port_bt["returns"]) >= 25:
                roll_win = 60 if len(port_bt["returns"]) >= 65 else 20
                bench_rets = nifty_bench.pct_change().dropna() if nifty_bench is not None else None
                st.plotly_chart(plot_rolling_risk(port_bt["returns"], bench_rets, window=roll_win), use_container_width=True)
            port_dd_episodes = compute_top_drawdowns(port_bt["equity"], top_k=5)
            if not port_dd_episodes.empty:
                st.markdown("##### Top Portfolio Drawdown Episodes")
                st.dataframe(
                    port_dd_episodes,
                    use_container_width=True,
                    hide_index=True,
                    column_config={"Depth (%)": st.column_config.NumberColumn(format="%.2f%%")},
                )
                st.download_button(
                    "Download Portfolio Top Drawdowns CSV",
                    data=dataframe_to_safe_csv_bytes(port_dd_episodes, index=False),
                    file_name=safe_filename("portfolio_top_drawdowns.csv"),
                    mime="text/csv",
                )
            port_eq_export = pd.DataFrame({
                "equity": port_bt["equity"],
                "daily_return_pct": port_bt["returns"] * 100.0,
            })
            port_eq_export.index.name = "date"
            st.download_button(
                "Export Portfolio Equity Curve (CSV)",
                data=dataframe_to_safe_csv_bytes(port_eq_export),
                file_name=safe_filename("portfolio_equity_curve.csv"),
                mime="text/csv",
            )
            if port_bt.get("rebalance_log"):
                with st.expander("Portfolio Rebalance History"):
                    port_rebal_df = pd.DataFrame(port_bt["rebalance_log"])
                    st.dataframe(port_rebal_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Export Portfolio Rebalance Log (CSV)",
                        data=dataframe_to_safe_csv_bytes(port_rebal_df, index=False),
                        file_name=safe_filename("portfolio_rebalance_log.csv"),
                        mime="text/csv",
                    )
        else:
            err = port_bt.get("error") if isinstance(port_bt, dict) else "No portfolio backtest data."
            st.warning(f"Weighted Portfolio Backtest: {err}")

    with cs_tabs[2]:
        st.markdown('<div class="section-title">Universe Regime Summary</div>', unsafe_allow_html=True)
        regime_summary = rank_df["regime"].value_counts()
        rc1, rc2, rc3, rc4 = st.columns(4)
        with rc1:
            st.markdown(render_metric_card("Bull Stocks", f"{int(regime_summary.get('bull', 0))}", "metric-positive"), unsafe_allow_html=True)
        with rc2:
            st.markdown(render_metric_card("Neutral Stocks", f"{int(regime_summary.get('neutral', 0))}", "metric-neutral"), unsafe_allow_html=True)
        with rc3:
            st.markdown(render_metric_card("Bear Stocks", f"{int(regime_summary.get('bear', 0))}", "metric-negative"), unsafe_allow_html=True)
        with rc4:
            st.markdown(render_metric_card("Avg Signal Strength", f"{rank_df['signal_strength'].mean():.3f}", "metric-highlight"), unsafe_allow_html=True)

        ic_results = res.get("ic_results")
        if ic_results and "error" not in ic_results:
            st.markdown('<div class="section-title">Information Coefficient Analysis</div>', unsafe_allow_html=True)

            st.markdown("""<div class="explain-box-purple">
                <strong>What IC Tells You:</strong> The Information Coefficient is the rank correlation between
                your signal scores today and actual forward returns. IC > 0.05 with t-stat > 2.0 indicates
                a statistically exploitable signal. IC > 0.10 is exceptional for daily equity signals.
                This is the single most important metric for evaluating signal quality.
            </div>""", unsafe_allow_html=True)

            ic_cols = st.columns(len(ic_results))
            for idx, (horizon, data) in enumerate(ic_results.items()):
                with ic_cols[idx]:
                    sig_icon = "PASS" if data["is_significant"] else "FAIL"
                    cls = "metric-positive" if data["is_significant"] else "metric-negative"
                    st.markdown(render_metric_card(
                        f"{horizon} IC",
                        f"{data['avg_ic']:.4f}",
                        cls,
                    ), unsafe_allow_html=True)
                    st.caption(f"t = {data['t_stat']:.1f} | Hit rate: {data['hit_rate']:.0f}% | {sig_icon}")

            st.plotly_chart(plot_rolling_ic(ic_results), use_container_width=True)

            any_sig = any(d["is_significant"] for d in ic_results.values())
            if any_sig:
                sig_horizons = [k for k, v in ic_results.items() if v["is_significant"]]
                st.markdown(f"""<div class="stat-sig" style="color:#00e88f;">
                    SIGNAL HAS PREDICTIVE POWER at {', '.join(sig_horizons)} horizons (t > 2.0)
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""<div class="stat-insig" style="color:#ff4757;">
                    SIGNAL DOES NOT SHOW SIGNIFICANT PREDICTIVE POWER (all t-stats < 2.0).
                    The cross-sectional signal may not contain exploitable information.
                </div>""", unsafe_allow_html=True)
        elif ic_results and "error" in ic_results:
            st.markdown('<div class="section-title">Information Coefficient</div>', unsafe_allow_html=True)
            st.warning(f"IC Analysis: {ic_results['error']}")
        else:
            st.info("Enable Information Coefficient Analysis in the sidebar to compute rolling IC.")

    with cs_tabs[3]:
        ls_result = res.get("ls_result")
        if ls_result and "error" not in ls_result:
            st.markdown('<div class="section-title">Long-Short Backtest</div>', unsafe_allow_html=True)

            st.markdown("""<div class="explain-box">
                <strong>Why Long-Short Matters:</strong> A long-only backtest conflates signal quality with
                market direction. The long-short test goes long top-ranked stocks and short bottom-ranked stocks,
                creating a dollar-neutral portfolio. If this generates positive returns, your signal has real
                cross-sectional predictive power independent of market beta.
            </div>""", unsafe_allow_html=True)

            ls1, ls2, ls3, ls4 = st.columns(4)
            with ls1:
                cls = "metric-positive" if ls_result["sharpe"] > 0 else "metric-negative"
                st.markdown(render_metric_card("L/S Sharpe", f"{ls_result['sharpe']:.2f}", cls), unsafe_allow_html=True)
            with ls2:
                cls = "metric-positive" if ls_result["total_return"] > 0 else "metric-negative"
                st.markdown(render_metric_card("L/S Total Return", f"{ls_result['total_return']:+.1f}%", cls), unsafe_allow_html=True)
            with ls3:
                cls = "metric-positive" if ls_result["cagr"] > 0 else "metric-negative"
                st.markdown(render_metric_card("L/S CAGR", f"{ls_result['cagr']:+.1f}%", cls), unsafe_allow_html=True)
            with ls4:
                st.markdown(render_metric_card("L/S Max DD", f"{ls_result['max_dd']:.1f}%", "metric-negative"), unsafe_allow_html=True)

            ls_metrics = ls_result.get("metrics", {})
            ls5, ls6, ls7, ls8 = st.columns(4)
            with ls5:
                st.markdown(render_metric_card("L/S Sortino", f"{ls_metrics.get('Sortino Ratio', 0):.2f}", "metric-neutral"), unsafe_allow_html=True)
            with ls6:
                st.markdown(render_metric_card("L/S Calmar", f"{ls_metrics.get('Calmar Ratio', 0):.2f}", "metric-neutral"), unsafe_allow_html=True)
            with ls7:
                st.markdown(render_metric_card("VaR (95% / 1d)", f"{ls_metrics.get('VaR (95%) (%)', 0):+.2f}%", "metric-negative"), unsafe_allow_html=True)
            with ls8:
                st.markdown(render_metric_card("CVaR (95% / 1d)", f"{ls_metrics.get('CVaR (95%) (%)', 0):+.2f}%", "metric-negative"), unsafe_allow_html=True)

            ls9, ls10, ls11, _ = st.columns(4)
            with ls9:
                st.markdown(render_metric_card("Avg Daily L/S", f"{ls_result['avg_daily_ls_return']:.1f} bps", "metric-neutral"), unsafe_allow_html=True)
            with ls10:
                st.markdown(render_metric_card("Max DD Days", f"{ls_metrics.get('Max Drawdown Days', 0)}", "metric-neutral"), unsafe_allow_html=True)
            with ls11:
                st.markdown(render_metric_card("Rebalances", f"{ls_result['n_rebalances']}", "metric-neutral"), unsafe_allow_html=True)

            st.plotly_chart(plot_long_short_equity(ls_result), use_container_width=True)
            st.plotly_chart(plot_ls_monthly_returns(ls_result["ls_returns"]), use_container_width=True)

            if ls_result["sharpe"] > 0.5:
                st.markdown("""<div class="stat-sig" style="color:#00e88f;">
                    LONG-SHORT PORTFOLIO SHOWS POSITIVE RISK-ADJUSTED RETURNS — signal has cross-sectional predictive power.
                </div>""", unsafe_allow_html=True)
            elif ls_result["sharpe"] > 0:
                st.markdown("""<div class="explain-box">
                    Long-short returns are positive but modest. Signal may have weak cross-sectional power
                    or may require cost optimization and better execution to be viable.
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""<div class="stat-insig" style="color:#ff4757;">
                    LONG-SHORT PORTFOLIO IS NEGATIVE — the signal does not reliably distinguish winners
                    from losers cross-sectionally. Consider alternative features or construction.
                </div>""", unsafe_allow_html=True)

            with st.expander("Rebalance Log (click to expand)"):
                rebal_df = pd.DataFrame(ls_result["rebalance_log"])
                rebal_df["longs"] = rebal_df["longs"].apply(lambda x: ", ".join(x))
                rebal_df["shorts"] = rebal_df["shorts"].apply(lambda x: ", ".join(x))
                st.dataframe(rebal_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Rebalance Log CSV",
                    data=dataframe_to_safe_csv_bytes(rebal_df, index=False),
                    file_name=safe_filename("long_short_rebalance_log.csv"),
                    mime="text/csv",
                )
        elif ls_result and "error" in ls_result:
            st.markdown('<div class="section-title">Long-Short Backtest</div>', unsafe_allow_html=True)
            st.warning(f"Long-Short: {ls_result['error']}")
        else:
            st.info("Enable Long-Short Backtest in the sidebar to simulate market-neutral returns.")
