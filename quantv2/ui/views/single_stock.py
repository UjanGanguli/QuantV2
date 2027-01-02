# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Single-Stock analysis workflow and results dashboard view."""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from quantv2.core.quant_engine import (
    BENCHMARK_TICKER,
    STOCK_SECTORS,
    STOCK_UNIVERSE,
    BacktestConfig,
    bootstrap_sharpe_ci,
    compute_factor_correlations,
    compute_features,
    compute_metrics,
    compute_top_drawdowns,
    cost_sensitivity_analysis,
    detect_regime,
    find_breakeven_cost,
    generate_signals,
    permutation_test_alpha,
    run_backtest,
    run_walk_forward,
)
from quantv2.data.data_layer import (
    SECTOR_TO_NEWS_CATEGORY,
    fetch_category_news,
    fetch_data,
    fetch_ticker_news,
    validate_ohlcv_bars,
)
from quantv2.data.trading_calendar import NSE_CALENDAR
from quantv2.ui.charts import (
    plot_candlestick_with_signals,
    plot_cost_sensitivity,
    plot_drawdown,
    plot_equity_curve,
    plot_factor_correlation_matrix,
    plot_factor_heatmap,
    plot_mc_cone,
    plot_monthly_returns,
    plot_regime_timeline,
    plot_rolling_factor_correlations,
    plot_rolling_risk,
    plot_sharpe_bootstrap,
    plot_walk_forward_equity,
    plot_walk_forward_results,
)
from quantv2.ui.views.helpers import (
    FACTOR_TOOLTIPS,
    dataframe_to_safe_csv_bytes,
    format_data_freshness,
    render_metric_card,
    safe_filename,
    short_window_warning,
)
from quantv2.ui.views.news import render_news_cards

TRADES_EXPORT_COLUMNS = (
    "date",
    "type",
    "price",
    "shares",
    "cost",
    "pnl_pct",
    "hold_days",
    "regime",
    "reason",
)

TRADES_CSV_HELP = "Export trade log CSV with stable columns: " + ", ".join(TRADES_EXPORT_COLUMNS) + "."


def prepare_trades_export_df(trades: list[dict] | pd.DataFrame) -> pd.DataFrame:
    """Return a trade-log DataFrame with formatted dates and stable column ordering."""
    if isinstance(trades, pd.DataFrame):
        if trades.empty:
            return pd.DataFrame(columns=list(TRADES_EXPORT_COLUMNS))
        df = trades.copy()
    else:
        if not trades:
            return pd.DataFrame(columns=list(TRADES_EXPORT_COLUMNS))
        df = pd.DataFrame(trades)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    extra_cols = [c for c in df.columns if c not in TRADES_EXPORT_COLUMNS]
    return df.reindex(columns=[*TRADES_EXPORT_COLUMNS, *extra_cols])


def build_trades_export_filename(
    ticker: str,
    strategy: str = "single_stock",
    start_date: str | None = None,
    end_date: str | None = None,
    period: str | None = None,
) -> str:
    """Build a sanitized CSV filename containing ticker, strategy, and date range."""
    clean_ticker = str(ticker or "").removesuffix(".NS").strip() or "ticker"
    clean_strategy = str(strategy or "single_stock").strip() or "single_stock"
    if start_date and end_date:
        date_range = f"{start_date}_to_{end_date}"
    else:
        date_range = str(period or "5y").strip() or "5y"
    return safe_filename(
        f"{clean_ticker}_{clean_strategy}_{date_range}_trades.csv",
        default="trades.csv",
    )


from quantv2.core.workload_limits import WorkloadLimitError, validate_date_range, validate_series_rows  # noqa: E402


def build_copy_summary_script(summary_text: str) -> str:
    """Build a clipboard script with the summary safely escaped for HTML."""
    payload = (
        json.dumps(summary_text)
        .replace("<", chr(92) + "u003c")
        .replace(">", chr(92) + "u003e")
        .replace("&", chr(92) + "u0026")
    )
    return (
        f"<script>if (navigator.clipboard) {{ navigator.clipboard.writeText({payload}).catch(() => {{}}); }}</script>"
    )


def build_run_summary_text(
    ticker: str,
    metrics: dict | None,
    run_context: dict | None = None,
    total_costs: float | None = None,
    initial_capital: float | None = None,
) -> str:
    """Build a plain-text run summary from displayed run details and headline metrics."""
    ctx = run_context or {}
    m = metrics or {}
    label = STOCK_UNIVERSE.get(ticker, ticker) or "Unknown Ticker"
    window_lbl = (
        f"{ctx['start_date']} to {ctx['end_date']}"
        if ctx.get("start_date") and ctx.get("end_date")
        else str(ctx.get("period", "N/A"))
    )

    def _fmt(key: str, fmt: str) -> str:
        val = m.get(key)
        if val is None:
            return "N/A"
        try:
            return format(float(val), fmt)
        except (TypeError, ValueError):
            return "N/A"

    lines = [
        f"QuantEngine v2 Run Summary: {label} ({ticker})",
        (
            f"Window: {window_lbl} | MA {ctx.get('ma_fast', 'N/A')}/{ctx.get('ma_slow', 'N/A')} | "
            f"Exec: {ctx.get('execution_timing', 'N/A')} | Cost: {ctx.get('cost_bps', 'N/A')} bps"
        ),
        (
            f"Total Return: {_fmt('Total Return (%)', '+.1f')}% | "
            f"CAGR: {_fmt('CAGR (%)', '+.1f')}% | "
            f"Sharpe: {_fmt('Sharpe Ratio', '.2f')} | "
            f"Max Drawdown: {_fmt('Max Drawdown (%)', '.1f')}%"
        ),
        (
            f"Sortino: {_fmt('Sortino Ratio', '.2f')} | "
            f"Calmar: {_fmt('Calmar Ratio', '.2f')} | "
            f"Ann. Vol: {_fmt('Ann. Volatility (%)', '.1f')}% | "
            f"Tail Ratio: {_fmt('Tail Ratio', '.2f')}"
        ),
    ]
    if "Beta" in m:
        lines.append(
            f"Beta: {_fmt('Beta', '.2f')} | "
            f"Alpha (ann.): {_fmt('Alpha (ann.)', '+.2f')}% | "
            f"Info Ratio: {_fmt('Information Ratio', '.2f')} | "
            f"Track. Error: {_fmt('Tracking Error (%)', '.1f')}%"
        )
    if total_costs is not None:
        cost_drag = (
            f"{(total_costs / initial_capital * 100):.2f}%" if initial_capital and initial_capital > 0 else "N/A"
        )
        lines.append(f"Total Costs: Rs. {total_costs:,.0f} | Cost Drag: {cost_drag}")
    if "participation_rate" in ctx or "clipped_trade_count" in ctx:
        part = ctx.get("participation_rate")
        part_lbl = "Uncapped" if part is None else f"{float(part) * 100:.1f}%"
        clipped_cnt = int(ctx.get("clipped_trade_count", 0))
        lines.append(f"Liquidity Cap: {part_lbl} | Clipped Trades: {clipped_cnt}")
    return "\n".join(lines)


def handle_single_stock_mode(
    p: dict,
    run_btn: bool,
    run_wf: bool,
    wf_folds: int,
    run_sig_test: bool,
    benchmark_choice: str,
    slippage: int,
    commission: int,
    random_seed: int,
    wf_train_pct: float = 0.7,
    wf_objective: str = "sharpe",
    wf_window_mode: str = "rolling",
) -> bool:
    """Execute Single-Stock backtest on run and render stored results.

    Returns False if execution halted early due to a validation/data error.
    """
    if run_btn:
        selected_ticker = p["selected_ticker"]
        period = p["period"]
        start_date_str = p["start_date"]
        end_date_str = p["end_date"]
        ma_fast = p["ma_fast"]
        ma_slow = p["ma_slow"]
        wt_mom = p["wt_mom"]
        wt_mr = p["wt_mr"]
        wt_vol = p["wt_vol"]
        use_vol_sizing = p["use_vol_sizing"]
        target_vol = p["target_vol"]
        max_position = p["max_position"]
        regime_aware = p["regime_aware"]
        quality_filter = p["quality_filter"]
        initial_capital = p["initial_capital"]
        slippage = p["slippage"]
        commission = p["commission"]
        execution_timing = p["execution_timing"]
        include_nse_charges = p["include_nse_charges"]
        integer_shares = p["integer_shares"]
        risk_free_rate = p["risk_free_rate"]
        use_wilder_rsi = p["use_wilder_rsi"]
        check_intraday_stops = p["check_intraday_stops"]
        atr_stop_mult_val = p["atr_stop_mult"]
        trailing_stop_val = p["trailing_stop_pct"]
        min_hold_days = p["min_hold_days"]
        max_hold_days_val = p["max_hold_days"]

        if start_date_str and end_date_str and start_date_str >= end_date_str:
            st.error("Custom Start Date must be earlier than End Date.")
            return False
        try:
            validate_date_range(start_date_str, end_date_str)
        except WorkloadLimitError as exc:
            st.error(str(exc))
            return False
        if int(ma_fast) >= int(ma_slow):
            st.error("Fast MA must be strictly smaller than Slow MA.")
            return False

        config = BacktestConfig(
            initial_capital=initial_capital,
            target_vol=target_vol,
            max_position_pct=max_position,
            exit_mc_threshold=float(p["exit_mc_threshold"]),
            rsi_exit=float(p["rsi_exit"]),
            base_slippage_bps=slippage,
            commission_bps=commission,
            use_vol_sizing=use_vol_sizing,
            mc_exit_horizon=int(p["mc_exit_horizon"]),
            mc_exit_sims=int(p["mc_exit_sims"]),
            lookback=int(p["lookback"]),
            random_seed=int(p["random_seed"]),
            execution_timing=execution_timing,
            include_nse_charges=include_nse_charges,
            atr_stop_mult=float(atr_stop_mult_val) if atr_stop_mult_val > 0 else None,
            trailing_stop_pct=float(trailing_stop_val) if trailing_stop_val > 0 else None,
            max_hold_days=int(max_hold_days_val) if max_hold_days_val > 0 else None,
            min_hold_days=int(min_hold_days),
            integer_shares=integer_shares,
            check_intraday_stops=check_intraday_stops,
            calendar=NSE_CALENDAR,
        )

        ticker_label = STOCK_UNIVERSE.get(selected_ticker, selected_ticker)
        with st.spinner(f"Fetching {ticker_label} data..."):
            raw_df = fetch_data(selected_ticker, period, start_date=start_date_str, end_date=end_date_str)

        if raw_df.empty:
            validation_error = raw_df.attrs.get("validation_error")
            if validation_error:
                st.warning(validation_error)
            else:
                st.error("Could not fetch data. Check your internet connection or try another ticker.")
            return False

        validation_error = validate_ohlcv_bars(raw_df, selected_ticker)
        if validation_error is not None:
            st.warning(validation_error)
            return False
        try:
            validate_series_rows(raw_df, ticker=selected_ticker)
        except WorkloadLimitError as exc:
            st.error(str(exc))
            return False
        if validation_error:
            st.warning(validation_error)
            return False

        with st.spinner("Computing features, regime & signals..."):
            featured_df = compute_features(raw_df, ma_fast, ma_slow, use_wilder_rsi=use_wilder_rsi)
            featured_df = detect_regime(featured_df)
            signal_df = generate_signals(
                featured_df,
                wt_mom,
                wt_mr,
                wt_vol,
                quality_filter=quality_filter,
                regime_aware=regime_aware,
            )

        if len(signal_df) <= config.lookback + 1:
            st.warning(
                "Not enough bars after feature warm-up for backtesting. Try a longer Data Period or smaller Slow MA."
            )
            return False

        with st.spinner("Running backtest with vol-targeted sizing..."):
            bt_result = run_backtest(signal_df, config)
            for cal_warn in bt_result.get("calendar_warnings", []):
                st.warning(cal_warn)
            if bt_result.get("liquidity_blocked_reason"):
                st.warning(bt_result["liquidity_blocked_reason"])

        with st.spinner("Computing benchmark..."):
            bench_series = None
            if benchmark_choice == "Nifty 50 (^NSEI)":
                nifty_df = fetch_data(BENCHMARK_TICKER, period, start_date=start_date_str, end_date=end_date_str)
                bench_err = nifty_df.attrs.get("validation_error")
                if bench_err:
                    st.warning(f"Benchmark data skipped: {bench_err}")
                elif not nifty_df.empty:
                    common_idx = bt_result["equity"].index.intersection(nifty_df.index)
                    if len(common_idx) > 10:
                        bench_series = nifty_df.loc[common_idx, "Close"].copy()
            if bench_series is None:
                bench_series = raw_df.loc[bt_result["equity"].index, "Close"].copy()
            bench_equity = bench_series / bench_series.iloc[0] * initial_capital
            bench_returns = bench_equity.pct_change().dropna()

        metrics = compute_metrics(
            bt_result["equity"],
            initial_capital,
            bench_returns,
            risk_free_rate=risk_free_rate,
            calendar=NSE_CALENDAR,
        )
        strat_returns = bt_result["equity"].pct_change().dropna()

        wf_results = None
        if run_wf:
            with st.spinner(f"Running {wf_folds}-fold {wf_window_mode} walk-forward validation ({wf_objective})..."):
                wf_results = run_walk_forward(
                    signal_df,
                    config,
                    n_folds=wf_folds,
                    train_pct=wf_train_pct,
                    objective=wf_objective,
                    window_mode=wf_window_mode,
                )

        sig_results = None
        perm_results = None
        if run_sig_test and len(strat_returns) > 30:
            with st.spinner("Running significance tests (bootstrap + permutation)..."):
                sig_results = bootstrap_sharpe_ci(
                    strat_returns,
                    risk_free_rate=risk_free_rate,
                    seed=int(random_seed),
                )
                perm_results = permutation_test_alpha(
                    strat_returns,
                    bench_returns,
                    seed=int(random_seed),
                )

        with st.spinner("Computing factor correlation diagnostics..."):
            factor_corr = compute_factor_correlations(signal_df)

        with st.spinner("Running cost sensitivity analysis (11 cost levels)..."):
            cost_sensitivity = cost_sensitivity_analysis(signal_df, config)
            breakeven_cost = find_breakeven_cost(cost_sensitivity)

        run_context = {
            "selected_ticker": selected_ticker,
            "period": period,
            "start_date": start_date_str,
            "end_date": end_date_str,
            "ma_fast": int(ma_fast),
            "ma_slow": int(ma_slow),
            "execution_timing": execution_timing,
            "cost_bps": int(slippage) + int(commission),
            "use_wilder_rsi": bool(use_wilder_rsi),
        }

        res_payload = {
            "signal_df": signal_df,
            "bt_result": bt_result,
            "metrics": metrics,
            "bench_equity": bench_equity,
            "bench_returns": bench_returns,
            "strat_returns": strat_returns,
            "ticker": selected_ticker,
            "raw_df": raw_df,
            "config": config,
            "wf_results": wf_results,
            "sig_results": sig_results,
            "perm_results": perm_results,
            "factor_corr": factor_corr,
            "cost_sensitivity": cost_sensitivity,
            "breakeven_cost": breakeven_cost,
            "run_context": run_context,
            "loaded_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "mode": "single",
        }
        st.session_state["results_single_v2"] = res_payload
        st.session_state["results_v2"] = res_payload

    active_res = st.session_state.get("results_single_v2")
    if active_res is None and st.session_state.get("results_v2", {}).get("mode") == "single":
        active_res = st.session_state["results_v2"]
    if active_res is not None:
        st.session_state["results_v2"] = active_res
        _render_single_stock_results(active_res, slippage, commission, current_params=p)
    return True


def _render_single_stock_results(
    res: dict,
    slippage: int,
    commission: int,
    current_params: dict | None = None,
) -> None:
    signal_df = res["signal_df"]
    bt = res["bt_result"]
    metrics = res["metrics"]
    bench_equity = res["bench_equity"]
    ticker = res["ticker"]
    config = res["config"]
    ctx = res.get("run_context") or {}
    if ctx:
        window_lbl = (
            f"{ctx['start_date']} to {ctx['end_date']}"
            if ctx.get("start_date") and ctx.get("end_date")
            else str(ctx.get("period", "5y"))
        )
        st.caption(
            f"Active Run: {STOCK_UNIVERSE.get(ticker, ticker)} ({ticker}) | "
            f"Window: {window_lbl} | MA {ctx.get('ma_fast')}/{ctx.get('ma_slow')} | "
            f"Exec: {ctx.get('execution_timing')} | Cost: {ctx.get('cost_bps')} bps"
        )
        freshness_source = res.get("raw_df") if res.get("raw_df") is not None else res.get("signal_df")
        st.caption(format_data_freshness(freshness_source, loaded_at=res.get("loaded_at")))
        window_warn = short_window_warning(len(res["raw_df"]))
        if window_warn:
            st.warning(window_warn)
        if current_params is not None:
            stale = any(
                [
                    current_params.get("selected_ticker") != ctx.get("selected_ticker"),
                    current_params.get("period") != ctx.get("period"),
                    current_params.get("start_date") != ctx.get("start_date"),
                    current_params.get("end_date") != ctx.get("end_date"),
                    int(current_params.get("ma_fast", 0)) != ctx.get("ma_fast"),
                    int(current_params.get("ma_slow", 0)) != ctx.get("ma_slow"),
                    current_params.get("execution_timing") != ctx.get("execution_timing"),
                    int(current_params.get("slippage", 0)) + int(current_params.get("commission", 0))
                    != ctx.get("cost_bps"),
                    bool(current_params.get("use_wilder_rsi")) != bool(ctx.get("use_wilder_rsi")),
                ]
            )
            if stale:
                st.info("Sidebar settings changed since this run. Click Run Strategy to refresh results.")

    st.markdown('<div class="section-title">Performance Summary</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)

    total_ret = metrics.get("Total Return (%)", 0)
    sharpe = metrics.get("Sharpe Ratio", 0)
    max_dd = metrics.get("Max Drawdown (%)", 0)
    cagr = metrics.get("CAGR (%)", 0)

    with m1:
        cls = "metric-positive" if total_ret >= 0 else "metric-negative"
        st.markdown(render_metric_card("Total Return", f"{total_ret:+.1f}%", cls), unsafe_allow_html=True)
    with m2:
        cls = "metric-positive" if sharpe >= 1 else ("metric-neutral" if sharpe >= 0.5 else "metric-negative")
        st.markdown(render_metric_card("Sharpe Ratio", f"{sharpe:.2f}", cls), unsafe_allow_html=True)
    with m3:
        st.markdown(render_metric_card("Max Drawdown", f"{max_dd:.1f}%", "metric-negative"), unsafe_allow_html=True)
    with m4:
        cls = "metric-positive" if cagr >= 0 else "metric-negative"
        st.markdown(render_metric_card("CAGR", f"{cagr:+.1f}%", cls), unsafe_allow_html=True)

    m5, m6, m7, m8 = st.columns(4)
    with m5:
        st.markdown(
            render_metric_card("Sortino", f"{metrics.get('Sortino Ratio', 0):.2f}", "metric-neutral"),
            unsafe_allow_html=True,
        )
    with m6:
        st.markdown(
            render_metric_card("Calmar", f"{metrics.get('Calmar Ratio', 0):.2f}", "metric-neutral"),
            unsafe_allow_html=True,
        )
    with m7:
        ann_vol = metrics.get("Ann. Volatility (%)", 0)
        st.markdown(render_metric_card("Ann. Vol", f"{ann_vol:.1f}%", "metric-neutral"), unsafe_allow_html=True)
    with m8:
        st.markdown(
            render_metric_card("Tail Ratio", f"{metrics.get('Tail Ratio', 0):.2f}", "metric-neutral"),
            unsafe_allow_html=True,
        )

    if "Beta" in metrics:
        ab1, ab2, ab3, ab4 = st.columns(4)
        with ab1:
            st.markdown(render_metric_card("Beta", f"{metrics['Beta']:.2f}", "metric-neutral"), unsafe_allow_html=True)
        with ab2:
            alpha = metrics.get("Alpha (ann.)", 0)
            cls = "metric-positive" if alpha >= 0 else "metric-negative"
            st.markdown(render_metric_card("Alpha (ann.)", f"{alpha:+.2f}%", cls), unsafe_allow_html=True)
        with ab3:
            ir = metrics.get("Information Ratio", 0)
            cls = "metric-positive" if ir >= 0.5 else "metric-neutral"
            st.markdown(render_metric_card("Info Ratio", f"{ir:.2f}", cls), unsafe_allow_html=True)
        with ab4:
            te = metrics.get("Tracking Error (%)", 0)
            st.markdown(render_metric_card("Track. Error", f"{te:.1f}%", "metric-neutral"), unsafe_allow_html=True)

    cost_col1, cost_col2, cost_col3, cost_col4 = st.columns(4)
    with cost_col1:
        st.markdown(
            render_metric_card("Total Costs", f"₹{bt['total_costs']:,.0f}", "metric-negative"), unsafe_allow_html=True
        )
    with cost_col2:
        cost_drag = bt["total_costs"] / config.initial_capital * 100
        st.markdown(render_metric_card("Cost Drag", f"{cost_drag:.2f}%", "metric-negative"), unsafe_allow_html=True)
    with cost_col3:
        st.markdown(
            render_metric_card("VaR (95% / 1d)", f"{metrics.get('VaR (95%) (%)', 0):+.2f}%", "metric-negative"),
            unsafe_allow_html=True,
        )
    with cost_col4:
        st.markdown(
            render_metric_card("CVaR (95% / 1d)", f"{metrics.get('CVaR (95%) (%)', 0):+.2f}%", "metric-negative"),
            unsafe_allow_html=True,
        )

    dd_dur1, dd_dur2, _, _ = st.columns(4)
    with dd_dur1:
        st.markdown(
            render_metric_card("Max DD Days", f"{metrics.get('Max Drawdown Days', 0)}", "metric-neutral"),
            unsafe_allow_html=True,
        )
    with dd_dur2:
        st.markdown(
            render_metric_card("Avg DD Days", f"{metrics.get('Avg Drawdown Days', 0):.1f}", "metric-neutral"),
            unsafe_allow_html=True,
        )

    bcol1, bcol2, bcol3, _ = st.columns([1, 1, 1, 1])
    with bcol1:
        if st.button("Pin Current Run as Baseline"):
            st.session_state["baseline_v2"] = {
                "equity": bt["equity"].copy(),
                "metrics": dict(metrics),
                "total_costs": bt["total_costs"],
                "label": f"Baseline ({STOCK_UNIVERSE.get(ticker, ticker)})",
            }
    with bcol2:
        if "baseline_v2" in st.session_state and st.button("Clear Baseline"):
            del st.session_state["baseline_v2"]
    with bcol3:
        if st.button("Copy Run Summary", key="w_copy_run_summary"):
            summary_text = build_run_summary_text(
                ticker=ticker,
                metrics=metrics,
                run_context=ctx,
                total_costs=bt.get("total_costs"),
                initial_capital=config.initial_capital,
            )
            components.html(build_copy_summary_script(summary_text), height=0)
            st.success("Run summary copied to clipboard.")

    baseline = st.session_state.get("baseline_v2")
    if baseline is not None:
        bm = baseline["metrics"]
        comp_df = pd.DataFrame(
            [
                {
                    "Run": "Current",
                    "Total Return (%)": metrics.get("Total Return (%)", 0),
                    "CAGR (%)": metrics.get("CAGR (%)", 0),
                    "Sharpe Ratio": metrics.get("Sharpe Ratio", 0),
                    "Calmar Ratio": metrics.get("Calmar Ratio", 0),
                    "Max Drawdown (%)": metrics.get("Max Drawdown (%)", 0),
                    "VaR 95% (%)": metrics.get("VaR (95%) (%)", 0),
                    "CVaR 95% (%)": metrics.get("CVaR (95%) (%)", 0),
                    "Total Costs (₹)": round(bt["total_costs"], 0),
                },
                {
                    "Run": baseline["label"],
                    "Total Return (%)": bm.get("Total Return (%)", 0),
                    "CAGR (%)": bm.get("CAGR (%)", 0),
                    "Sharpe Ratio": bm.get("Sharpe Ratio", 0),
                    "Calmar Ratio": bm.get("Calmar Ratio", 0),
                    "Max Drawdown (%)": bm.get("Max Drawdown (%)", 0),
                    "VaR 95% (%)": bm.get("VaR (95%) (%)", 0),
                    "CVaR 95% (%)": bm.get("CVaR (95%) (%)", 0),
                    "Total Costs (₹)": round(baseline["total_costs"], 0),
                },
            ]
        )
        st.dataframe(
            comp_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Total Return (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "CAGR (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "Sharpe Ratio": st.column_config.NumberColumn(format="%.2f"),
                "Calmar Ratio": st.column_config.NumberColumn(format="%.2f"),
                "Max Drawdown (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "VaR 95% (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "CVaR 95% (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "Total Costs (₹)": st.column_config.NumberColumn(format="₹%,.0f"),
            },
        )

    st.markdown("###")

    tabs = st.tabs(
        [
            "Price & Signals",
            "Equity & Drawdown",
            "Regime Analysis",
            "Monte Carlo",
            "Factor Analysis",
            "Factor Correlations",
            "Cost Sensitivity",
            "Walk-Forward",
            "Significance Tests",
            "Trade Log",
            "How It Works",
            "Stock & Sector News",
        ]
    )

    with tabs[0]:
        ticker_title = STOCK_UNIVERSE.get(ticker, ticker)
        fig = plot_candlestick_with_signals(
            signal_df,
            bt["signals"],
            title=f"{ticker_title} — Price Action",
        )
        st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        col_eq, col_dd = st.columns([1, 1])
        with col_eq:
            base_eq = baseline["equity"] if baseline is not None else None
            base_lbl = baseline["label"] if baseline is not None else "Baseline"
            st.plotly_chart(plot_equity_curve(bt["equity"], bench_equity, base_eq, base_lbl), use_container_width=True)
        with col_dd:
            st.plotly_chart(plot_drawdown(bt["equity"]), use_container_width=True)
        st.plotly_chart(plot_monthly_returns(bt["equity"]), use_container_width=True)
        st.plotly_chart(
            plot_rolling_risk(res["strat_returns"], res.get("bench_returns")),
            use_container_width=True,
        )
        dd_episodes = compute_top_drawdowns(bt["equity"], top_k=5)
        if not dd_episodes.empty:
            st.markdown("##### Top Drawdown Episodes")
            st.dataframe(
                dd_episodes,
                use_container_width=True,
                hide_index=True,
                column_config={"Depth (%)": st.column_config.NumberColumn(format="%.2f%%")},
            )
            st.download_button(
                "Download Top Drawdowns CSV",
                data=dataframe_to_safe_csv_bytes(dd_episodes, index=False),
                file_name=safe_filename(
                    f"{ticker.removesuffix('.NS')}_top_drawdowns.csv",
                    default="top_drawdowns.csv",
                ),
                mime="text/csv",
            )
        eq_export_df = pd.DataFrame(
            {
                "equity": bt["equity"],
                "daily_return_pct": bt["equity"].pct_change().fillna(0.0) * 100.0,
            }
        ).join(
            signal_df[["Close", "signal", "signal_strength", "trend_regime", "vol_regime"]],
            how="left",
        )
        eq_export_df.index.name = "date"
        st.download_button(
            "Download Equity & Signals CSV",
            data=dataframe_to_safe_csv_bytes(eq_export_df),
            file_name=safe_filename(
                f"{ticker.replace('.NS', '')}_equity_signals.csv",
                default="equity_signals.csv",
            ),
            mime="text/csv",
        )

    with tabs[2]:
        st.markdown(
            """<div class="explain-box">
            <strong>Regime Detection:</strong> The system classifies each day into trend regimes
            (bull/bear/neutral) based on price vs. slow MA and 60-day returns, and volatility regimes
            (low/normal/high) based on percentile rank of 20-day realized vol within a 1-year window.
            Signals are scaled down in bear markets and high-vol environments.
        </div>""",
            unsafe_allow_html=True,
        )

        st.plotly_chart(plot_regime_timeline(signal_df), use_container_width=True)

        latest = signal_df.iloc[-1]
        trend_cls = {"bull": "regime-bull", "bear": "regime-bear", "neutral": "regime-neutral"}
        vol_cls = {"low_vol": "regime-bull", "normal": "regime-neutral", "high_vol": "regime-bear"}

        st.markdown(
            f"""
        <div style="display:flex; gap:20px; margin:16px 0;">
            <div>Current Trend: <span class="{trend_cls.get(latest["trend_regime"], "regime-neutral")}">{latest["trend_regime"].upper()}</span></div>
            <div>Vol Regime: <span class="{vol_cls.get(latest["vol_regime"], "regime-neutral")}">{latest["vol_regime"].upper().replace("_", " ")}</span></div>
            <div style="color:#6b6b80;">Confidence: {latest["regime_confidence"]:.1%}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        regime_counts = signal_df["trend_regime"].value_counts()
        r1, r2, r3 = st.columns(3)
        r1.metric("Bull Days", int(regime_counts.get("bull", 0)))
        r2.metric("Neutral Days", int(regime_counts.get("neutral", 0)))
        r3.metric("Bear Days", int(regime_counts.get("bear", 0)))

    with tabs[3]:
        st.markdown(
            """<div class="explain-box">
            <strong>Monte Carlo Simulation:</strong> Bootstrapped from historical daily returns.
            The cone shows probability-weighted ranges of future price paths. Sample paths
            (thin lines) show individual simulated trajectories. Mean vs. median divergence
            indicates return distribution skewness.
        </div>""",
            unsafe_allow_html=True,
        )

        mc_horizon = st.slider("Projection Horizon (days)", 10, 90, 30, key="mc_slider")
        last_price = float(signal_df["Close"].iloc[-1])
        fig_mc = plot_mc_cone(signal_df["returns"].values, last_price, mc_horizon)
        st.plotly_chart(fig_mc, use_container_width=True)

    with tabs[4]:
        st.plotly_chart(plot_factor_heatmap(signal_df), use_container_width=True)

        st.markdown(
            """<div class="explain-box">
            <strong>Factor Scores in v2:</strong> Unlike v1's binary on/off, factors now produce
            <em>graded</em> scores. Momentum gives partial credit for weaker trends. Mean reversion
            scores scale with RSI depth and Bollinger %B confirmation. Volume scores grade by
            z-score magnitude. This continuous scoring feeds into cross-sectional ranking.
        </div>""",
            unsafe_allow_html=True,
        )

        fcol1, fcol2, fcol3 = st.columns(3)
        with fcol1:
            st.metric(
                "Days Momentum Active",
                int(signal_df["score_momentum"].gt(0).sum()),
                help=FACTOR_TOOLTIPS["momentum"],
            )
        with fcol2:
            st.metric(
                "Days Mean Rev. Active",
                int(signal_df["score_mean_rev"].gt(0).sum()),
                help=FACTOR_TOOLTIPS["mean_reversion"],
            )
        with fcol3:
            st.metric(
                "Days Volume Active",
                int(signal_df["score_volume"].gt(0).sum()),
                help=FACTOR_TOOLTIPS["volume"],
            )
        st.metric(
            "Total BUY Signals Generated",
            int(signal_df["signal"].sum()),
            help=FACTOR_TOOLTIPS["signal_score"],
        )

    with tabs[5]:
        factor_corr = res.get("factor_corr")
        if factor_corr is None:
            st.info("Factor correlation data not available.")
        else:
            st.markdown(
                """<div class="explain-box">
                <strong>Why This Matters:</strong> If your factors are highly correlated, your "multi-factor"
                model is really just one bet wearing multiple hats. Ideal factor correlations are near zero
                or slightly negative — meaning each factor provides independent information. Correlations
                above ±0.7 mean two factors are essentially redundant.
            </div>""",
                unsafe_allow_html=True,
            )

            corr_col1, corr_col2 = st.columns([1, 1])
            with corr_col1:
                st.plotly_chart(plot_factor_correlation_matrix(factor_corr["static"]), use_container_width=True)
            with corr_col2:
                st.plotly_chart(plot_rolling_factor_correlations(factor_corr["rolling"]), use_container_width=True)
                rolling = pd.DataFrame(factor_corr["rolling"])
                st.download_button(
                    "Download Rolling Factor Correlations CSV",
                    data=dataframe_to_safe_csv_bytes(rolling, index_label="date"),
                    file_name=safe_filename(
                        f"{ticker.removesuffix('.NS')}_rolling_factor_correlations.csv",
                        default="rolling_factor_correlations.csv",
                    ),
                    mime="text/csv",
                )

            static = factor_corr["static"]
            max_corr = static.where(np.triu(np.ones(static.shape), k=1).astype(bool)).stack()
            worst_pair = max_corr.abs().idxmax()
            worst_val = max_corr.loc[worst_pair]

            if abs(worst_val) > 0.7:
                st.markdown(
                    f"""<div class="explain-box-warn">
                    <strong>Warning — High correlation detected:</strong> {worst_pair[0]} × {worst_pair[1]}
                    has ρ = {worst_val:.3f}. These factors are providing overlapping information.
                    Consider removing one or orthogonalizing them.
                </div>""",
                    unsafe_allow_html=True,
                )
            elif abs(worst_val) > 0.4:
                st.markdown(
                    f"""<div class="explain-box">
                    <strong>Moderate correlation:</strong> {worst_pair[0]} × {worst_pair[1]}
                    has ρ = {worst_val:.3f}. Acceptable but not ideal — some information overlap exists.
                </div>""",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""<div class="explain-box-purple">
                    <strong>PASS — Good factor independence:</strong> Maximum pairwise correlation is
                    ρ = {worst_val:.3f} ({worst_pair[0]} × {worst_pair[1]}).
                    Your factors are providing substantially independent signals.
                </div>""",
                    unsafe_allow_html=True,
                )

    with tabs[6]:
        cost_sensitivity = res.get("cost_sensitivity")
        breakeven_cost = res.get("breakeven_cost", 0)

        if cost_sensitivity is None or cost_sensitivity.empty:
            st.info("Cost sensitivity data not available.")
        else:
            st.markdown(
                """<div class="explain-box">
                <strong>What This Shows:</strong> Strategy Sharpe ratio and total return as a function
                of round-trip transaction costs. The breakeven cost is where Sharpe hits zero — if your
                real-world costs exceed this, the strategy destroys value. A strategy that breaks even
                below 20 bps is fragile; above 50 bps is robust.
            </div>""",
                unsafe_allow_html=True,
            )

            st.plotly_chart(plot_cost_sensitivity(cost_sensitivity, breakeven_cost), use_container_width=True)

            be_cls = (
                "metric-positive"
                if breakeven_cost > 30
                else ("metric-neutral" if breakeven_cost > 15 else "metric-negative")
            )
            be_text = f"{breakeven_cost:.0f} bps" if breakeven_cost < float("inf") else "∞ (always positive)"
            be_verdict = (
                "Robust"
                if breakeven_cost > 50
                else "Acceptable"
                if breakeven_cost > 25
                else "Fragile"
                if breakeven_cost > 10
                else "Not viable"
            )

            cs1, cs2, cs3, cs4 = st.columns(4)
            with cs1:
                st.markdown(render_metric_card("Breakeven Cost", be_text, be_cls), unsafe_allow_html=True)
            with cs2:
                zero_cost_sharpe = cost_sensitivity[cost_sensitivity["cost_bps"] == 0]["sharpe"].values
                if len(zero_cost_sharpe) > 0:
                    st.markdown(
                        render_metric_card("Zero-Cost Sharpe", f"{zero_cost_sharpe[0]:.2f}", "metric-neutral"),
                        unsafe_allow_html=True,
                    )
            with cs3:
                st.markdown(render_metric_card("Verdict", be_verdict, be_cls), unsafe_allow_html=True)
            with cs4:
                current_cost = slippage + commission
                current_sharpe = cost_sensitivity[
                    cost_sensitivity["cost_bps"].between(current_cost - 3, current_cost + 3)
                ]["sharpe"].values
                if len(current_sharpe) > 0:
                    st.markdown(
                        render_metric_card(f"Sharpe @ {current_cost}bps", f"{current_sharpe[0]:.2f}", "metric-neutral"),
                        unsafe_allow_html=True,
                    )

            st.markdown("##### Full Cost Schedule")
            st.dataframe(cost_sensitivity, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Cost Sensitivity CSV",
                data=dataframe_to_safe_csv_bytes(cost_sensitivity, index=False),
                file_name=safe_filename(
                    f"{ticker.replace('.NS', '')}_cost_sensitivity.csv",
                    default="cost_sensitivity.csv",
                ),
                mime="text/csv",
            )

    with tabs[7]:
        wf_results = res.get("wf_results")
        if wf_results is None:
            st.markdown(
                """<div class="explain-box-warn">
                Walk-forward validation is disabled. Enable it in the sidebar to see out-of-sample
                performance across multiple time folds. This is the most important test for determining
                if your strategy has real predictive power vs. being overfit to historical data.
            </div>""",
                unsafe_allow_html=True,
            )
        elif not wf_results["folds"]:
            st.warning("Not enough data for walk-forward validation. Try using a longer data period (5y).")
        else:
            st.markdown(
                """<div class="explain-box-purple">
                <strong>Walk-Forward Validation:</strong> The data is split into rolling folds. For each fold,
                the strategy is evaluated ONLY on the out-of-sample (unseen) portion. If OOS performance is
                consistently positive, the strategy likely has real edge. If OOS results are erratic or negative,
                in-sample results are likely overfit.
            </div>""",
                unsafe_allow_html=True,
            )

            wf_fig = plot_walk_forward_results(wf_results)
            if wf_fig:
                st.plotly_chart(wf_fig, use_container_width=True)
            wf_eq_fig = plot_walk_forward_equity(wf_results, config.initial_capital)
            if wf_eq_fig:
                st.plotly_chart(wf_eq_fig, use_container_width=True)

            wm1, wm2, wm3, wm4 = st.columns(4)
            wm1.metric("Avg OOS Sharpe", f"{wf_results['avg_oos_sharpe']:.2f}")
            wm2.metric("Avg OOS Return", f"{wf_results['avg_oos_return']:+.1f}%")
            wm3.metric("Sharpe Stability (σ)", f"{wf_results['sharpe_stability']:.2f}")
            wm4.metric("Consistency (% +ve folds)", f"{wf_results['consistency']:.0f}%")

            st.markdown("##### Fold Details")
            st.dataframe(pd.DataFrame(wf_results["folds"]), use_container_width=True, hide_index=True)

    with tabs[8]:
        sig_results = res.get("sig_results")
        perm_results = res.get("perm_results")

        if sig_results is None:
            st.markdown(
                """<div class="explain-box-warn">
                Statistical significance tests are disabled. Enable them in the sidebar to check
                if your Sharpe ratio and alpha are statistically different from zero.
            </div>""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """<div class="explain-box-purple">
                <strong>Why This Matters:</strong> A positive Sharpe ratio doesn't mean you have alpha —
                it could be noise. These tests quantify the probability that your results occurred by chance.
                A p-value < 0.05 means there's less than a 5% chance the result is random.
            </div>""",
                unsafe_allow_html=True,
            )

            st.markdown("##### Bootstrap Sharpe Ratio")
            sig_class = "stat-sig" if sig_results["is_significant"] else "stat-insig"
            sig_text = (
                "STATISTICALLY SIGNIFICANT (p < 0.05)"
                if sig_results["is_significant"]
                else "NOT SIGNIFICANT (p ≥ 0.05)"
            )
            sig_color = "#00e88f" if sig_results["is_significant"] else "#ff4757"

            st.markdown(
                f'<div class="{sig_class}" style="color:{sig_color};">{sig_text} &nbsp;—&nbsp; p = {sig_results["p_value"]:.4f}</div>',
                unsafe_allow_html=True,
            )

            bs1, bs2, bs3, bs4 = st.columns(4)
            bs1.metric("Bootstrap Mean Sharpe", f"{sig_results['sharpe_mean']:.3f}")
            bs2.metric("95% CI Lower", f"{sig_results['ci_low']:.3f}")
            bs3.metric("95% CI Upper", f"{sig_results['ci_high']:.3f}")
            bs4.metric("p-value", f"{sig_results['p_value']:.4f}")

            st.plotly_chart(
                plot_sharpe_bootstrap(
                    sig_results["distribution"],
                    sig_results["ci_low"],
                    sig_results["ci_high"],
                    sig_results["sharpe_mean"],
                ),
                use_container_width=True,
            )

            if perm_results:
                st.markdown("##### Permutation Test for Alpha")
                perm_class = "stat-sig" if perm_results["is_significant"] else "stat-insig"
                perm_text = "ALPHA IS SIGNIFICANT" if perm_results["is_significant"] else "ALPHA NOT SIGNIFICANT"
                perm_color = "#00e88f" if perm_results["is_significant"] else "#ff4757"

                st.markdown(
                    f'<div class="{perm_class}" style="color:{perm_color};">{perm_text} &nbsp;—&nbsp; p = {perm_results["p_value"]:.4f} &nbsp;|&nbsp; Observed α = {perm_results["observed_alpha"]:+.3f}%</div>',
                    unsafe_allow_html=True,
                )

    with tabs[9]:
        if bt["trades"]:
            trade_df = prepare_trades_export_df(bt["trades"])

            sells = [t for t in bt["trades"] if t["type"] == "SELL"]
            if sells:
                wins = len([t for t in sells if t.get("pnl_pct", 0) > 0])
                losses = len([t for t in sells if t.get("pnl_pct", 0) <= 0])
                avg_win = np.mean([t["pnl_pct"] for t in sells if t.get("pnl_pct", 0) > 0]) if wins else 0
                avg_loss = np.mean([t["pnl_pct"] for t in sells if t.get("pnl_pct", 0) <= 0]) if losses else 0
                avg_hold = np.mean([t.get("hold_days", 0) for t in sells])

                tc1, tc2, tc3, tc4 = st.columns(4)
                tc1.metric("Total Round-Trips", len(sells))
                tc2.metric("Win / Loss", f"{wins} / {losses}")
                tc3.metric("Avg Win / Avg Loss", f"{avg_win:+.1f}% / {avg_loss:+.1f}%")
                tc4.metric("Avg Holding Period", f"{avg_hold:.0f} days")

                st.markdown("##### Trade Performance by Regime")
                regime_trades = {}
                for t in sells:
                    r = t.get("regime", "unknown")
                    if r not in regime_trades:
                        regime_trades[r] = []
                    regime_trades[r].append(t.get("pnl_pct", 0))

                regime_cols = st.columns(len(regime_trades))
                for idx, (regime, pnls) in enumerate(regime_trades.items()):
                    with regime_cols[idx]:
                        avg_pnl = np.mean(pnls)
                        st.metric(f"{regime.title()} Regime", f"{avg_pnl:+.2f}% avg ({len(pnls)} trades)")

                reason_groups = {}
                for t in sells:
                    rsn = str(t.get("reason", "SIGNAL"))
                    reason_groups.setdefault(rsn, []).append(t)
                reason_rows = [
                    {
                        "Exit Reason": rsn,
                        "Trades": len(grp),
                        "Win Rate (%)": round(sum(1 for g in grp if g.get("pnl_pct", 0) > 0) / len(grp) * 100.0, 1),
                        "Avg P&L (%)": round(float(np.mean([g.get("pnl_pct", 0) for g in grp])), 2),
                        "Avg Hold (bars)": round(float(np.mean([g.get("hold_days", 0) for g in grp])), 1),
                    }
                    for rsn, grp in reason_groups.items()
                ]
                if reason_rows:
                    st.markdown("##### Trade Summary by Exit Reason")
                    reason_df = pd.DataFrame(reason_rows).sort_values("Trades", ascending=False)
                    st.dataframe(
                        reason_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Win Rate (%)": st.column_config.NumberColumn(format="%.1f%%"),
                            "Avg P&L (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                            "Avg Hold (bars)": st.column_config.NumberColumn(format="%.1f"),
                        },
                    )

            st.dataframe(
                trade_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "price": st.column_config.NumberColumn("Price (₹)", format="₹%,.2f"),
                    "shares": st.column_config.NumberColumn("Shares", format="%.2f"),
                    "cost": st.column_config.NumberColumn("Cost (₹)", format="₹%,.0f"),
                    "pnl_pct": st.column_config.NumberColumn("P&L (%)", format="%+.2f%%"),
                },
            )
            dl1, dl2, _ = st.columns([1, 1, 2])
            strategy_tag = (
                f"ma_{ctx['ma_fast']}_{ctx['ma_slow']}" if ctx.get("ma_fast") and ctx.get("ma_slow") else "single_stock"
            )
            trades_csv_filename = build_trades_export_filename(
                ticker,
                strategy=strategy_tag,
                start_date=ctx.get("start_date"),
                end_date=ctx.get("end_date"),
                period=ctx.get("period"),
            )
            with dl1:
                st.download_button(
                    "Download Trade Log CSV",
                    data=dataframe_to_safe_csv_bytes(trade_df, index=False),
                    file_name=safe_filename(trades_csv_filename, default="trades.csv"),
                    mime="text/csv",
                    help=TRADES_CSV_HELP,
                )
            with dl2:
                st.download_button(
                    "Download Trade Log JSON",
                    data=trade_df.to_json(orient="records", indent=2).encode("utf-8"),
                    file_name=safe_filename(
                        f"{ticker.replace('.NS', '')}_trades.json",
                        default="trades.json",
                    ),
                    mime="application/json",
                )
        else:
            st.info("No trades were executed. Try adjusting the factor weights or MA periods.")

    with tabs[10]:
        st.markdown(
            """
        <div class="explain-box">
        <strong>Strategy Logic v2 — What Changed</strong><br><br>

        <strong>1. Graded Factor Scores</strong><br>
        v1 used binary on/off signals. v2 uses continuous scores — momentum gives partial credit,
        mean reversion scales with RSI depth, volume scores grade by z-score magnitude. This creates
        a richer signal that feeds into cross-sectional ranking.<br><br>

        <strong>2. Regime-Aware Execution</strong><br>
        The system classifies each day into trend regimes (bull/bear/neutral) and volatility regimes
        (low/normal/high). In bear markets, signal thresholds are tightened and exit triggers loosened.
        In bull markets, the system gives trades more room to run.<br><br>

        <strong>3. Vol-Targeted Sizing</strong><br>
        Instead of going 100% in or out, position size is calibrated so the position's volatility
        contribution ≈ your target (default 15% annualized). High-vol stocks get smaller positions;
        low-vol stocks get larger positions. This normalizes risk across different names.<br><br>

        <strong>4. Walk-Forward Validation</strong><br>
        The data is split into multiple rolling windows. The strategy is evaluated only on
        out-of-sample (unseen) portions. This prevents the classic mistake of overfitting to
        historical data via parameter tuning.<br><br>

        <strong>5. Statistical Significance</strong><br>
        Bootstrap resampling creates a distribution of possible Sharpe ratios. If the 95% confidence
        interval doesn't include zero, the strategy's edge is statistically significant at the 5% level.
        Permutation tests check whether alpha over buy-and-hold is real or random.
        </div>
        """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
        <div class="explain-box">
        <strong>New Metrics Explained</strong><br><br>

        <strong>Information Ratio:</strong> Active return ÷ tracking error. Measures skill per unit of
        active risk taken. Above 0.5 is good, above 1.0 is exceptional.<br>
        <strong>Tracking Error:</strong> Volatility of the difference between strategy and benchmark returns.<br>
        <strong>Tail Ratio:</strong> 95th percentile gain ÷ 5th percentile loss. > 1 means positive skew.<br>
        <strong>Cost Drag:</strong> Total transaction costs as a percentage of starting capital.
        </div>
        """,
            unsafe_allow_html=True,
        )

    with tabs[11]:
        st.markdown("##### Stock & Sector News")
        sector = STOCK_SECTORS.get(ticker, "")
        related_cat = SECTOR_TO_NEWS_CATEGORY.get(sector, "India Equities & Indices")
        load_news = st.toggle(
            f"Load headlines for {STOCK_UNIVERSE.get(ticker, ticker)} ({related_cat})",
            value=False,
            key="w_load_single_stock_news",
        )
        if load_news:
            with st.spinner("Fetching stock & sector headlines..."):
                stock_items = fetch_ticker_news(ticker, category=f"{ticker.replace('.NS', '')} News", max_items=6)
                cat_items = fetch_category_news(related_cat, limit=8)
            combined = []
            seen = set()
            for item in stock_items + cat_items:
                dedup_key = item["link"] or item["title"].lower()
                if dedup_key not in seen:
                    seen.add(dedup_key)
                    combined.append(item)
            render_news_cards(
                combined,
                empty_message="No recent news items available for this ticker or sector.",
                csv_filename=f"{ticker.replace('.NS', '')}_news.csv",
            )
        else:
            st.info(
                f"Headlines load on demand to keep backtesting fast. Toggle on above to fetch recent "
                f"news for {STOCK_UNIVERSE.get(ticker, ticker)} and {related_cat}, or open Market News mode."
            )

    st.markdown("---")
    latest = signal_df.iloc[-1]
    sig_text = "BUY" if latest["signal"] == 1 else "HOLD / FLAT"
    sig_class = "signal-buy" if latest["signal"] == 1 else "signal-hold"

    st.markdown(
        f"""
    <div style="display:flex; align-items:center; gap:16px; margin-top:8px; flex-wrap:wrap;">
        <span style="font-family:'JetBrains Mono'; color:#6b6b80; font-size:0.8rem;">CURRENT SIGNAL →</span>
        <span class="{sig_class}">{sig_text}</span>
        <span style="color:#6b6b80; font-size:0.8rem;">
            Score: {latest["signal_strength"]:.2f} &nbsp;|&nbsp;
            RSI: {latest["RSI"]:.1f} &nbsp;|&nbsp;
            Vol: {latest["volatility_20d"] * 100:.1f}% &nbsp;|&nbsp;
            Regime: {latest["trend_regime"].upper()}
        </span>
    </div>
    """,
        unsafe_allow_html=True,
    )
