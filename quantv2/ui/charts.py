# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Plotly charting builders for Quantitative Strategy Engine v2."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quantv2.core.quant_engine import monte_carlo_cone

CHART_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(10,10,15,0.6)",
    font=dict(family="Outfit, sans-serif", color="#a0a0b8"),
    margin=dict(l=40, r=20, t=64, b=56),
    xaxis=dict(gridcolor="#1e1e30", zerolinecolor="#1e1e30"),
    yaxis=dict(gridcolor="#1e1e30", zerolinecolor="#1e1e30"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11), orientation="h", x=0, y=-0.08, yanchor="top"),
    hovermode="x unified",
)


def plot_candlestick_with_signals(df, signals, title="Price Action & Signals"):
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=[title, "RSI", "Volume"],
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            increasing_line_color="#00e88f",
            decreasing_line_color="#ff4757",
            increasing_fillcolor="#00e88f",
            decreasing_fillcolor="#ff4757",
            name="Price",
            line=dict(width=1),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ma_fast"],
            mode="lines",
            line=dict(color="#5b7fff", width=1.2),
            name="MA Fast",
            opacity=0.8,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ma_slow"],
            mode="lines",
            line=dict(color="#ffb347", width=1.2),
            name="MA Slow",
            opacity=0.8,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["BB_upper"],
            mode="lines",
            line=dict(color="rgba(91,127,255,0.2)", width=0.8),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["BB_lower"],
            mode="lines",
            line=dict(color="rgba(91,127,255,0.2)", width=0.8),
            fill="tonexty",
            fillcolor="rgba(91,127,255,0.04)",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    buys = [s for s in signals if s["action"] == "BUY"]
    sells = [s for s in signals if s["action"] == "SELL"]
    if buys:
        fig.add_trace(
            go.Scatter(
                x=[b["date"] for b in buys],
                y=[b["price"] for b in buys],
                mode="markers",
                marker=dict(symbol="triangle-up", size=12, color="#00e88f", line=dict(width=1, color="#fff")),
                name="BUY",
            ),
            row=1,
            col=1,
        )
    if sells:
        fig.add_trace(
            go.Scatter(
                x=[s["date"] for s in sells],
                y=[s["price"] for s in sells],
                mode="markers",
                marker=dict(symbol="triangle-down", size=12, color="#ff4757", line=dict(width=1, color="#fff")),
                name="SELL",
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(x=df.index, y=df["RSI"], mode="lines", line=dict(color="#5b7fff", width=1.2), showlegend=False),
        row=2,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dot", line_color="#ff4757", opacity=0.5, row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#00e88f", opacity=0.5, row=2, col=1)
    fig.add_hrect(y0=30, y1=70, fillcolor="rgba(91,127,255,0.04)", line_width=0, row=2, col=1)

    colors = ["#00e88f" if c >= o else "#ff4757" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=colors, opacity=0.6, showlegend=False), row=3, col=1)

    fig.update_layout(**CHART_LAYOUT, height=680, showlegend=True)
    fig.update_xaxes(rangeslider_visible=False)
    return fig


def plot_equity_curve(equity, benchmark_equity=None, baseline_equity=None, baseline_label="Baseline"):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=equity.values,
            mode="lines",
            line=dict(color="#00e88f", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(0,232,143,0.06)",
            name="Strategy",
        )
    )
    if benchmark_equity is not None:
        fig.add_trace(
            go.Scatter(
                x=benchmark_equity.index,
                y=benchmark_equity.values,
                mode="lines",
                line=dict(color="#6b6b80", width=1.5, dash="dot"),
                name="Benchmark",
            )
        )
    if baseline_equity is not None:
        fig.add_trace(
            go.Scatter(
                x=baseline_equity.index,
                y=baseline_equity.values,
                mode="lines",
                line=dict(color="#ffb347", width=1.6, dash="dash"),
                name=baseline_label,
            )
        )
    fig.update_layout(**CHART_LAYOUT, height=350, title="Equity Curve (₹)")
    return fig


def plot_drawdown(equity):
    dd = (equity / equity.cummax() - 1) * 100
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dd.index,
            y=dd.values,
            mode="lines",
            line=dict(color="#ff4757", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(255,71,87,0.1)",
            name="Drawdown",
        )
    )
    fig.update_layout(**CHART_LAYOUT, height=250, title="Drawdown (%)")
    return fig


def plot_monthly_returns(equity):
    monthly = equity.resample("ME").last().pct_change().dropna()
    monthly_df = pd.DataFrame({"Month": monthly.index.strftime("%b %Y"), "Return": monthly.values * 100})
    colors = ["#00e88f" if r >= 0 else "#ff4757" for r in monthly_df["Return"]]
    fig = go.Figure(go.Bar(x=monthly_df["Month"], y=monthly_df["Return"], marker_color=colors, opacity=0.85))
    fig.update_layout(**CHART_LAYOUT, height=280, title="Monthly Returns (%)")
    return fig


def plot_mc_cone(returns_arr, last_price, horizon=30, n_sims=1000):
    mc = monte_carlo_cone(returns_arr, last_price, horizon, n_sims)
    days = list(range(1, horizon + 1))

    fig = go.Figure()

    fig.add_trace(go.Scatter(x=days, y=mc["p95"], mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=days,
            y=mc["p5"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(91,127,255,0.05)",
            name="5-95th pctl",
        )
    )

    fig.add_trace(go.Scatter(x=days, y=mc["p90"], mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=days,
            y=mc["p10"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(91,127,255,0.08)",
            name="10-90th pctl",
        )
    )

    fig.add_trace(go.Scatter(x=days, y=mc["p75"], mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=days,
            y=mc["p25"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(91,127,255,0.15)",
            name="25-75th pctl",
        )
    )

    fig.add_trace(go.Scatter(x=days, y=mc["p50"], mode="lines", line=dict(color="#5b7fff", width=2), name="Median"))
    fig.add_trace(
        go.Scatter(x=days, y=mc["mean"], mode="lines", line=dict(color="#a855f7", width=1.5, dash="dash"), name="Mean")
    )

    for path in mc["paths"][:15]:
        fig.add_trace(
            go.Scatter(
                x=days, y=path, mode="lines", line=dict(color="rgba(91,127,255,0.08)", width=0.5), showlegend=False
            )
        )

    fig.add_hline(y=last_price, line_dash="dot", line_color="#6b6b80", opacity=0.5)
    fig.update_layout(
        **CHART_LAYOUT, height=380, title=f"Monte Carlo {horizon}-Day Projection (₹)", xaxis_title="Days Forward"
    )
    return fig


def plot_factor_heatmap(df):
    recent = df.tail(60)[["score_momentum", "score_mean_rev", "score_volume"]].copy()
    recent.columns = ["Momentum", "Mean Reversion", "Volume"]
    fig = go.Figure(
        go.Heatmap(
            z=recent.values.T,
            x=recent.index.strftime("%d %b"),
            y=["Momentum", "Mean Rev.", "Volume"],
            colorscale=[[0, "#12121a"], [0.3, "#1a1a28"], [0.6, "#2a4a3a"], [1, "#00e88f"]],
            showscale=False,
        )
    )
    fig.update_layout(**CHART_LAYOUT, height=180, title="Factor Activation (Last 60 Days)")
    fig.update_yaxes(tickfont=dict(size=10))
    return fig


def plot_regime_timeline(df):
    """Regime timeline visualization."""
    recent = df.tail(252).copy()

    regime_colors = {"bull": "#00e88f", "bear": "#ff4757", "neutral": "#5b7fff"}

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.6, 0.4],
        subplot_titles=["Price + Trend Regime", "Volatility Regime"],
    )

    fig.add_trace(
        go.Scatter(
            x=recent.index, y=recent["Close"], mode="lines", line=dict(color="#e8e8ef", width=1.5), name="Price"
        ),
        row=1,
        col=1,
    )

    for regime, color in regime_colors.items():
        mask = recent["trend_regime"] == regime
        if mask.any():
            fig.add_trace(
                go.Scatter(
                    x=recent.index[mask],
                    y=recent["Close"][mask],
                    mode="markers",
                    marker=dict(color=color, size=3),
                    name=regime.title(),
                ),
                row=1,
                col=1,
            )

    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["volatility_20d"] * 100,
            mode="lines",
            line=dict(color="#a855f7", width=1.5),
            name="20d Vol",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["volatility_60d"] * 100,
            mode="lines",
            line=dict(color="#6b6b80", width=1, dash="dot"),
            name="60d Vol",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(**CHART_LAYOUT, height=450, showlegend=True)
    return fig


def plot_sharpe_bootstrap(sharpe_dist, ci_low, ci_high, observed_sharpe):
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=sharpe_dist,
            nbinsx=60,
            marker_color="rgba(91,127,255,0.5)",
            marker_line=dict(color="#5b7fff", width=0.5),
            name="Bootstrap Sharpe",
        )
    )
    fig.add_vline(
        x=0,
        line_dash="solid",
        line_color="#ff4757",
        line_width=2,
        annotation_text="Sharpe = 0",
        annotation_position="top",
    )
    fig.add_vline(
        x=observed_sharpe,
        line_dash="solid",
        line_color="#00e88f",
        line_width=2,
        annotation_text=f"Observed: {observed_sharpe:.2f}",
        annotation_position="top",
    )
    fig.add_vrect(x0=ci_low, x1=ci_high, fillcolor="rgba(168,85,247,0.1)", line_width=0, annotation_text="95% CI")
    fig.update_layout(
        **CHART_LAYOUT,
        height=300,
        title="Bootstrap Sharpe Ratio Distribution",
        xaxis_title="Sharpe Ratio",
        yaxis_title="Frequency",
    )
    return fig


def plot_walk_forward_results(wf_results):
    folds = wf_results["folds"]
    if not folds:
        return None

    fig = make_subplots(rows=1, cols=2, subplot_titles=["OOS Return by Fold", "OOS Sharpe by Fold"])

    fold_nums = [f["fold"] for f in folds]
    oos_returns = [f["oos_return"] for f in folds]
    oos_sharpes = [f["oos_sharpe"] for f in folds]

    colors_ret = ["#00e88f" if r >= 0 else "#ff4757" for r in oos_returns]
    colors_sh = ["#00e88f" if s >= 0 else "#ff4757" for s in oos_sharpes]

    fig.add_trace(go.Bar(x=fold_nums, y=oos_returns, marker_color=colors_ret, name="OOS Return %"), row=1, col=1)
    fig.add_trace(go.Bar(x=fold_nums, y=oos_sharpes, marker_color=colors_sh, name="OOS Sharpe"), row=1, col=2)

    fig.update_layout(**CHART_LAYOUT, height=300, showlegend=False)
    fig.update_xaxes(title_text="Fold", row=1, col=1)
    fig.update_xaxes(title_text="Fold", row=1, col=2)
    return fig


def plot_walk_forward_equity(wf_results, initial_capital: float = 100000.0):
    """Chain fold out-of-sample equity curves into a continuous normalized OOS equity curve."""
    equities = wf_results.get("oos_equities") or []
    if not equities:
        return None

    stitched = []
    cur_cap = float(initial_capital)
    for eq in equities:
        if len(eq) < 2 or eq.iloc[0] <= 0:
            continue
        norm = (eq / eq.iloc[0]) * cur_cap
        cur_cap = float(norm.iloc[-1])
        stitched.append(norm)

    if not stitched:
        return None

    full_oos = pd.concat(stitched)
    full_oos = full_oos[~full_oos.index.duplicated(keep="last")].sort_index()
    fig = go.Figure(
        go.Scatter(
            x=full_oos.index,
            y=full_oos.values,
            mode="lines",
            line=dict(color="#a855f7", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(168,85,247,0.08)",
            name="Stitched OOS Equity",
        )
    )
    fig.update_layout(**CHART_LAYOUT, height=320, title="Stitched Out-of-Sample Walk-Forward Equity (₹)")
    return fig


def plot_rolling_risk(strategy_returns: pd.Series, benchmark_returns: pd.Series = None, window: int = 60):
    """Plot rolling 60-day annualized Sharpe and rolling 60-day Beta vs benchmark."""
    roll_mean = strategy_returns.rolling(window).mean()
    roll_std = strategy_returns.rolling(window).std().replace(0.0, np.nan)
    roll_sharpe = (roll_mean / roll_std) * np.sqrt(252)

    has_bench = benchmark_returns is not None and len(benchmark_returns) > window
    rows = 2 if has_bench else 1
    titles = ["Rolling 60-Day Sharpe", "Rolling 60-Day Beta"] if has_bench else ["Rolling 60-Day Sharpe"]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.1, subplot_titles=titles)

    clean_sh = roll_sharpe.dropna()
    fig.add_trace(
        go.Scatter(
            x=clean_sh.index,
            y=clean_sh.values,
            mode="lines",
            line=dict(color="#00e88f", width=1.8),
            name="Rolling Sharpe",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#6b6b80", opacity=0.6, row=1, col=1)

    if has_bench:
        aligned = pd.concat([strategy_returns, benchmark_returns], axis=1, join="inner").dropna()
        if len(aligned) > window:
            aligned.columns = ["s", "b"]
            roll_cov = aligned["s"].rolling(window).cov(aligned["b"])
            roll_var = aligned["b"].rolling(window).var().replace(0.0, np.nan)
            roll_beta = (roll_cov / roll_var).dropna()
            fig.add_trace(
                go.Scatter(
                    x=roll_beta.index,
                    y=roll_beta.values,
                    mode="lines",
                    line=dict(color="#5b7fff", width=1.8),
                    name="Rolling Beta",
                ),
                row=2,
                col=1,
            )
            fig.add_hline(y=1.0, line_dash="dot", line_color="#ffb347", opacity=0.5, row=2, col=1)

    fig.update_layout(**CHART_LAYOUT, height=420 if has_bench else 260, showlegend=True)
    return fig


def plot_rolling_ic(ic_results: dict) -> go.Figure:
    """Plot rolling IC for multiple forward horizons."""
    fig = make_subplots(
        rows=len(ic_results),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[f"{k} Forward IC (avg={v['avg_ic']:.4f}, t={v['t_stat']:.1f})" for k, v in ic_results.items()],
    )

    colors = ["#5b7fff", "#00e88f", "#a855f7"]
    for i, (horizon, data) in enumerate(ic_results.items()):
        ic_s = data["ic_series"]
        ic_smooth = ic_s.rolling(20, min_periods=5).mean()

        fig.add_trace(
            go.Scatter(
                x=ic_s.index,
                y=ic_s.values,
                mode="lines",
                line=dict(color=colors[i % 3], width=0.6),
                opacity=0.3,
                name=f"{horizon} IC (raw)",
                showlegend=False,
            ),
            row=i + 1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=ic_smooth.index,
                y=ic_smooth.values,
                mode="lines",
                line=dict(color=colors[i % 3], width=2),
                name=f"{horizon} IC (20d avg)",
            ),
            row=i + 1,
            col=1,
        )

        fig.add_hline(y=0, line_dash="solid", line_color="#ff4757", line_width=1, opacity=0.5, row=i + 1, col=1)
        fig.add_hline(
            y=data["avg_ic"], line_dash="dash", line_color="#ffb347", line_width=1, opacity=0.7, row=i + 1, col=1
        )

    height = max(300, 200 * len(ic_results))
    fig.update_layout(**CHART_LAYOUT, height=height, showlegend=True)
    return fig


def plot_factor_correlation_matrix(corr_matrix: pd.DataFrame) -> go.Figure:
    """Heatmap of factor correlations."""
    labels = corr_matrix.columns.tolist()
    fig = go.Figure(
        go.Heatmap(
            z=corr_matrix.values,
            x=labels,
            y=labels,
            colorscale=[[0, "#ff4757"], [0.5, "#12121a"], [1, "#00e88f"]],
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(corr_matrix.values, 3),
            texttemplate="%{text}",
            textfont=dict(size=14, family="JetBrains Mono"),
            showscale=True,
            colorbar=dict(title="ρ"),
        )
    )
    fig.update_layout(**CHART_LAYOUT, height=320, title="Factor Rank Correlation Matrix (Spearman)")
    fig.update_xaxes(side="bottom")
    fig.update_yaxes(autorange="reversed")
    return fig


def plot_rolling_factor_correlations(rolling_corrs: dict) -> go.Figure:
    """Time series of rolling pairwise factor correlations."""
    fig = go.Figure()
    colors = ["#5b7fff", "#00e88f", "#a855f7"]

    for i, (pair_name, series) in enumerate(rolling_corrs.items()):
        clean = series.dropna()
        fig.add_trace(
            go.Scatter(
                x=clean.index,
                y=clean.values,
                mode="lines",
                line=dict(color=colors[i % 3], width=1.5),
                name=pair_name,
            )
        )

    fig.add_hline(y=0, line_dash="solid", line_color="#6b6b80", line_width=1, opacity=0.5)
    fig.add_hline(
        y=0.7,
        line_dash="dot",
        line_color="#ff4757",
        line_width=1,
        opacity=0.5,
        annotation_text="High correlation danger zone",
    )
    fig.add_hline(y=-0.7, line_dash="dot", line_color="#ff4757", line_width=1, opacity=0.5)

    fig.update_layout(**CHART_LAYOUT, height=320, title="Rolling 60-Day Factor Correlations", yaxis_title="Spearman ρ")
    return fig


def plot_cost_sensitivity(sensitivity_df: pd.DataFrame, breakeven: float) -> go.Figure:
    """Plot Sharpe ratio as a function of transaction costs."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Sharpe vs. Cost", "Return vs. Cost"])

    colors = ["#00e88f" if s >= 0 else "#ff4757" for s in sensitivity_df["sharpe"]]
    fig.add_trace(
        go.Scatter(
            x=sensitivity_df["cost_bps"],
            y=sensitivity_df["sharpe"],
            mode="lines+markers",
            line=dict(color="#5b7fff", width=2.5),
            marker=dict(size=8, color=colors, line=dict(width=1, color="#fff")),
            name="Sharpe Ratio",
        ),
        row=1,
        col=1,
    )

    fig.add_hline(y=0, line_dash="solid", line_color="#ff4757", line_width=1.5, opacity=0.7, row=1, col=1)

    if breakeven < float("inf") and breakeven > 0:
        fig.add_vline(
            x=breakeven,
            line_dash="dash",
            line_color="#ffb347",
            line_width=1.5,
            annotation_text=f"Breakeven: {breakeven:.0f} bps",
            row=1,
            col=1,
        )

    ret_colors = ["#00e88f" if r >= 0 else "#ff4757" for r in sensitivity_df["total_return_pct"]]
    fig.add_trace(
        go.Scatter(
            x=sensitivity_df["cost_bps"],
            y=sensitivity_df["total_return_pct"],
            mode="lines+markers",
            line=dict(color="#a855f7", width=2.5),
            marker=dict(size=8, color=ret_colors, line=dict(width=1, color="#fff")),
            name="Total Return %",
        ),
        row=1,
        col=2,
    )

    fig.add_hline(y=0, line_dash="solid", line_color="#ff4757", line_width=1.5, opacity=0.7, row=1, col=2)

    fig.update_xaxes(title_text="Round-Trip Cost (bps)", row=1, col=1)
    fig.update_xaxes(title_text="Round-Trip Cost (bps)", row=1, col=2)
    fig.update_layout(**CHART_LAYOUT, height=350, showlegend=False)
    return fig


def plot_long_short_equity(ls_result: dict) -> go.Figure:
    """Plot long-short equity curve with long-only comparison."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=ls_result["ls_equity"].index,
            y=ls_result["ls_equity"].values,
            mode="lines",
            line=dict(color="#a855f7", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(168,85,247,0.06)",
            name="Long-Short (market neutral)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=ls_result["long_equity"].index,
            y=ls_result["long_equity"].values,
            mode="lines",
            line=dict(color="#00e88f", width=1.5, dash="dot"),
            name="Long Leg Only",
        )
    )

    fig.add_hline(y=ls_result["ls_equity"].iloc[0], line_dash="dot", line_color="#6b6b80", opacity=0.5)

    fig.update_layout(
        **CHART_LAYOUT,
        height=380,
        title="Long-Short Equity Curve (₹) — Tests Signal Quality Independent of Market Direction",
    )
    return fig


def plot_ls_monthly_returns(ls_returns: pd.Series) -> go.Figure:
    """Monthly L/S return bars."""
    monthly = ls_returns.resample("ME").sum() * 100
    monthly_df = pd.DataFrame({"Month": monthly.index.strftime("%b %Y"), "Return": monthly.values})
    colors = ["#a855f7" if r >= 0 else "#ff4757" for r in monthly_df["Return"]]
    fig = go.Figure(go.Bar(x=monthly_df["Month"], y=monthly_df["Return"], marker_color=colors, opacity=0.85))
    fig.update_layout(**CHART_LAYOUT, height=280, title="Monthly Long-Short Returns (%)")
    return fig


def plot_holdings_correlation(universe_data: dict, tickers: list, window: int = 120) -> go.Figure:
    """Plot trailing daily return correlation matrix for selected portfolio holdings."""
    valid_tickers = [t for t in tickers if t in universe_data and not universe_data[t].empty]
    if len(valid_tickers) < 2:
        fig = go.Figure()
        fig.update_layout(**CHART_LAYOUT, height=300, title="Selected Holdings Correlation (Need >= 2 stocks)")
        return fig

    ret_df = pd.DataFrame(
        {t.replace(".NS", ""): universe_data[t]["Close"].pct_change().tail(window) for t in valid_tickers}
    ).dropna(how="all")

    if len(ret_df) < 10 or ret_df.shape[1] < 2:
        fig = go.Figure()
        fig.update_layout(**CHART_LAYOUT, height=300, title="Selected Holdings Correlation (Insufficient Data)")
        return fig

    corr = ret_df.corr()
    labels = corr.columns.tolist()
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=labels,
            y=labels,
            colorscale=[[0, "#5b7fff"], [0.5, "#12121a"], [1, "#00e88f"]],
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=12, family="JetBrains Mono"),
            showscale=True,
            colorbar=dict(title="Corr"),
        )
    )
    fig.update_layout(**CHART_LAYOUT, height=360, title=f"Selected Holdings Return Correlation ({window}d)")
    fig.update_xaxes(side="bottom")
    fig.update_yaxes(autorange="reversed")
    return fig
