"""
╔══════════════════════════════════════════════════════════════════╗
║   QUANTITATIVE TRADING STRATEGY ENGINE  v2.0                     ║
║   Production-Grade Multi-Factor Signal + Portfolio Construction  ║
║   Walk-Forward Validation · Vol-Targeting · Regime Detection     ║
║   Cross-Sectional Ranking · Monte Carlo · Significance Testing   ║
║   Author: Ujan | Built for NSE Equities                          ║
╚══════════════════════════════════════════════════════════════════╝
"""

import json
import logging
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
from typing import Dict

logger = logging.getLogger(__name__)

from quant_engine import (
    BENCHMARK_TICKER,
    STOCK_SECTORS,
    STOCK_UNIVERSE,
    UNIVERSE_PRESETS,
    BacktestConfig,
    RegimeState,
    apply_sector_cap,
    bootstrap_sharpe_ci,
    compute_factor_correlations,
    compute_features,
    compute_metrics,
    compute_position_size,
    compute_rolling_ic,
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

# ══════════════════════════════════════════════════════════════════
# PAGE CONFIG & THEME
# ══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="QuantEngine v2",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;700&family=Outfit:wght@300;400;500;600;700&display=swap');

    :root {
        --bg-primary: #0a0a0f;
        --bg-card: #12121a;
        --bg-card-hover: #1a1a28;
        --accent-green: #00e88f;
        --accent-red: #ff4757;
        --accent-blue: #5b7fff;
        --accent-amber: #ffb347;
        --accent-purple: #a855f7;
        --text-primary: #e8e8ef;
        --text-muted: #6b6b80;
        --border: #1e1e30;
    }

    .stApp { font-family: 'Outfit', sans-serif; }

    .main-header {
        font-family: 'Outfit', sans-serif;
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -0.5px;
        margin-bottom: 0;
        background: linear-gradient(135deg, #fff 0%, #5b7fff 50%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .sub-header {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        color: #6b6b80;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-top: -8px;
    }

    .metric-card {
        background: linear-gradient(145deg, #12121a, #1a1a28);
        border: 1px solid #1e1e30;
        border-radius: 12px;
        padding: 20px 24px;
        margin: 6px 0;
    }

    .metric-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        color: #6b6b80;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 4px;
    }

    .metric-value {
        font-family: 'Outfit', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        color: #e8e8ef;
    }

    .metric-positive { color: #00e88f; }
    .metric-negative { color: #ff4757; }
    .metric-neutral { color: #5b7fff; }
    .metric-highlight { color: #a855f7; }

    .signal-buy {
        background: rgba(0, 232, 143, 0.12);
        color: #00e88f;
        padding: 4px 14px;
        border-radius: 20px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid rgba(0, 232, 143, 0.25);
        display: inline-block;
    }

    .signal-hold {
        background: rgba(107, 107, 128, 0.12);
        color: #6b6b80;
        padding: 4px 14px;
        border-radius: 20px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid rgba(107, 107, 128, 0.25);
        display: inline-block;
    }

    .section-title {
        font-family: 'Outfit', sans-serif;
        font-size: 1.1rem;
        font-weight: 600;
        color: #e8e8ef;
        padding-bottom: 8px;
        border-bottom: 1px solid #1e1e30;
        margin: 24px 0 16px 0;
    }

    .explain-box {
        background: rgba(91, 127, 255, 0.06);
        border-left: 3px solid #5b7fff;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        margin: 10px 0;
        font-size: 0.88rem;
        color: #a0a0b8;
        line-height: 1.6;
    }

    .explain-box-warn {
        background: rgba(255, 179, 71, 0.06);
        border-left: 3px solid #ffb347;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        margin: 10px 0;
        font-size: 0.88rem;
        color: #a0a0b8;
        line-height: 1.6;
    }

    .explain-box-purple {
        background: rgba(168, 85, 247, 0.06);
        border-left: 3px solid #a855f7;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        margin: 10px 0;
        font-size: 0.88rem;
        color: #a0a0b8;
        line-height: 1.6;
    }

    .regime-bull {
        background: rgba(0, 232, 143, 0.15);
        color: #00e88f;
        padding: 3px 12px;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
    }

    .regime-bear {
        background: rgba(255, 71, 87, 0.15);
        color: #ff4757;
        padding: 3px 12px;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
    }

    .regime-neutral {
        background: rgba(91, 127, 255, 0.15);
        color: #5b7fff;
        padding: 3px 12px;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
    }

    .stat-sig {
        background: rgba(0, 232, 143, 0.1);
        border: 1px solid rgba(0, 232, 143, 0.3);
        padding: 8px 16px;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
    }

    .stat-insig {
        background: rgba(255, 71, 87, 0.1);
        border: 1px solid rgba(255, 71, 87, 0.3);
        padding: 8px 16px;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display:none;}

    div[data-testid="stSidebar"] {
        background: #0d0d14;
        border-right: 1px solid #1e1e30;
    }

    div[data-testid="stSidebar"] .stMarkdown p {
        font-family: 'Outfit', sans-serif;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# DATA LAYER
# ══════════════════════════════════════════════════════════════════

@st.cache_data(ttl=900, show_spinner=False)
def fetch_data(ticker: str, period: str = "5y", auto_adjust: bool = True) -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance with corporate-action adjustment."""
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=auto_adjust, progress=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.dropna(inplace=True)
    return df


@st.cache_data(ttl=900, show_spinner=False)
def fetch_multi(tickers: list, period: str = "5y") -> Dict[str, pd.DataFrame]:
    """Fetch OHLCV data for multiple tickers in a concurrent batch with per-ticker fallback."""
    data: Dict[str, pd.DataFrame] = {}
    if not tickers:
        return data

    try:
        batch = yf.download(
            tickers,
            period=period,
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
    except Exception as exc:
        logger.warning("Batch yfinance download failed; falling back to per-ticker fetch: %s", exc)
        batch = pd.DataFrame()

    if not batch.empty and isinstance(batch.columns, pd.MultiIndex):
        top_level = set(batch.columns.get_level_values(0))
        for t in tickers:
            if t in top_level:
                sub = batch[t][["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
                if len(sub) > 100:
                    data[t] = sub

    # Fallback for any missing ticker
    for t in tickers:
        if t not in data:
            df = fetch_data(t, period)
            if not df.empty and len(df) > 100:
                data[t] = df
    return data


# ══════════════════════════════════════════════════════════════════
# CHARTING
# ══════════════════════════════════════════════════════════════════

CHART_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(10,10,15,0.6)",
    font=dict(family="Outfit, sans-serif", color="#a0a0b8"),
    margin=dict(l=40, r=20, t=40, b=30),
    xaxis=dict(gridcolor="#1e1e30", zerolinecolor="#1e1e30"),
    yaxis=dict(gridcolor="#1e1e30", zerolinecolor="#1e1e30"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
)


def plot_candlestick_with_signals(df, signals, title="Price Action & Signals"):
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        vertical_spacing=0.03, row_heights=[0.6, 0.2, 0.2],
        subplot_titles=[title, "RSI", "Volume"],
    )

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        increasing_line_color="#00e88f", decreasing_line_color="#ff4757",
        increasing_fillcolor="#00e88f", decreasing_fillcolor="#ff4757",
        name="Price", line=dict(width=1),
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=df["ma_fast"], mode="lines",
        line=dict(color="#5b7fff", width=1.2), name="MA Fast", opacity=0.8), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["ma_slow"], mode="lines",
        line=dict(color="#ffb347", width=1.2), name="MA Slow", opacity=0.8), row=1, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=df["BB_upper"], mode="lines",
        line=dict(color="rgba(91,127,255,0.2)", width=0.8), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_lower"], mode="lines",
        line=dict(color="rgba(91,127,255,0.2)", width=0.8),
        fill="tonexty", fillcolor="rgba(91,127,255,0.04)", showlegend=False), row=1, col=1)

    buys = [s for s in signals if s["action"] == "BUY"]
    sells = [s for s in signals if s["action"] == "SELL"]
    if buys:
        fig.add_trace(go.Scatter(
            x=[b["date"] for b in buys], y=[b["price"] for b in buys],
            mode="markers", marker=dict(symbol="triangle-up", size=12, color="#00e88f",
            line=dict(width=1, color="#fff")), name="BUY"), row=1, col=1)
    if sells:
        fig.add_trace(go.Scatter(
            x=[s["date"] for s in sells], y=[s["price"] for s in sells],
            mode="markers", marker=dict(symbol="triangle-down", size=12, color="#ff4757",
            line=dict(width=1, color="#fff")), name="SELL"), row=1, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], mode="lines",
        line=dict(color="#5b7fff", width=1.2), showlegend=False), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#ff4757", opacity=0.5, row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#00e88f", opacity=0.5, row=2, col=1)
    fig.add_hrect(y0=30, y1=70, fillcolor="rgba(91,127,255,0.04)", line_width=0, row=2, col=1)

    colors = ["#00e88f" if c >= o else "#ff4757" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=colors, opacity=0.6,
        showlegend=False), row=3, col=1)

    fig.update_layout(**CHART_LAYOUT, height=680, showlegend=True)
    fig.update_xaxes(rangeslider_visible=False)
    return fig


def plot_equity_curve(equity, benchmark_equity=None, baseline_equity=None, baseline_label="Baseline"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=equity.index, y=equity.values, mode="lines",
        line=dict(color="#00e88f", width=2.2),
        fill="tozeroy", fillcolor="rgba(0,232,143,0.06)", name="Strategy"))
    if benchmark_equity is not None:
        fig.add_trace(go.Scatter(x=benchmark_equity.index, y=benchmark_equity.values, mode="lines",
            line=dict(color="#6b6b80", width=1.5, dash="dot"), name="Benchmark"))
    if baseline_equity is not None:
        fig.add_trace(go.Scatter(x=baseline_equity.index, y=baseline_equity.values, mode="lines",
            line=dict(color="#ffb347", width=1.6, dash="dash"), name=baseline_label))
    fig.update_layout(**CHART_LAYOUT, height=350, title="Equity Curve (₹)")
    return fig


def plot_drawdown(equity):
    dd = (equity / equity.cummax() - 1) * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dd.index, y=dd.values, mode="lines",
        line=dict(color="#ff4757", width=1.5),
        fill="tozeroy", fillcolor="rgba(255,71,87,0.1)", name="Drawdown"))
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

    # Fan chart layers
    fig.add_trace(go.Scatter(x=days, y=mc["p95"], mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=days, y=mc["p5"], mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(91,127,255,0.05)", name="5-95th pctl"))

    fig.add_trace(go.Scatter(x=days, y=mc["p90"], mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=days, y=mc["p10"], mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(91,127,255,0.08)", name="10-90th pctl"))

    fig.add_trace(go.Scatter(x=days, y=mc["p75"], mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=days, y=mc["p25"], mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(91,127,255,0.15)", name="25-75th pctl"))

    fig.add_trace(go.Scatter(x=days, y=mc["p50"], mode="lines",
        line=dict(color="#5b7fff", width=2), name="Median"))
    fig.add_trace(go.Scatter(x=days, y=mc["mean"], mode="lines",
        line=dict(color="#a855f7", width=1.5, dash="dash"), name="Mean"))

    # Sample paths
    for path in mc["paths"][:15]:
        fig.add_trace(go.Scatter(x=days, y=path, mode="lines",
            line=dict(color="rgba(91,127,255,0.08)", width=0.5), showlegend=False))

    fig.add_hline(y=last_price, line_dash="dot", line_color="#6b6b80", opacity=0.5)
    fig.update_layout(**CHART_LAYOUT, height=380, title=f"Monte Carlo {horizon}-Day Projection (₹)",
        xaxis_title="Days Forward")
    return fig


def plot_factor_heatmap(df):
    recent = df.tail(60)[["score_momentum", "score_mean_rev", "score_volume"]].copy()
    recent.columns = ["Momentum", "Mean Reversion", "Volume"]
    fig = go.Figure(go.Heatmap(
        z=recent.values.T, x=recent.index.strftime("%d %b"),
        y=["Momentum", "Mean Rev.", "Volume"],
        colorscale=[[0, "#12121a"], [0.3, "#1a1a28"], [0.6, "#2a4a3a"], [1, "#00e88f"]],
        showscale=False,
    ))
    fig.update_layout(**CHART_LAYOUT, height=180, title="Factor Activation (Last 60 Days)")
    fig.update_yaxes(tickfont=dict(size=10))
    return fig


def plot_regime_timeline(df):
    """Regime timeline visualization."""
    recent = df.tail(252).copy()  # last year

    regime_colors = {"bull": "#00e88f", "bear": "#ff4757", "neutral": "#5b7fff"}
    vol_colors = {"low_vol": "#00e88f", "normal": "#ffb347", "high_vol": "#ff4757"}

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        row_heights=[0.6, 0.4], subplot_titles=["Price + Trend Regime", "Volatility Regime"])

    fig.add_trace(go.Scatter(x=recent.index, y=recent["Close"], mode="lines",
        line=dict(color="#e8e8ef", width=1.5), name="Price"), row=1, col=1)

    # Color background by regime
    for regime, color in regime_colors.items():
        mask = recent["trend_regime"] == regime
        if mask.any():
            fig.add_trace(go.Scatter(
                x=recent.index[mask], y=recent["Close"][mask],
                mode="markers", marker=dict(color=color, size=3), name=regime.title(),
            ), row=1, col=1)

    # Vol regime
    fig.add_trace(go.Scatter(x=recent.index, y=recent["volatility_20d"] * 100, mode="lines",
        line=dict(color="#a855f7", width=1.5), name="20d Vol"), row=2, col=1)
    fig.add_trace(go.Scatter(x=recent.index, y=recent["volatility_60d"] * 100, mode="lines",
        line=dict(color="#6b6b80", width=1, dash="dot"), name="60d Vol"), row=2, col=1)

    fig.update_layout(**CHART_LAYOUT, height=450, showlegend=True)
    return fig


def plot_sharpe_bootstrap(sharpe_dist, ci_low, ci_high, observed_sharpe):
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=sharpe_dist, nbinsx=60, marker_color="rgba(91,127,255,0.5)",
        marker_line=dict(color="#5b7fff", width=0.5), name="Bootstrap Sharpe",
    ))
    fig.add_vline(x=0, line_dash="solid", line_color="#ff4757", line_width=2,
        annotation_text="Sharpe = 0", annotation_position="top")
    fig.add_vline(x=observed_sharpe, line_dash="solid", line_color="#00e88f", line_width=2,
        annotation_text=f"Observed: {observed_sharpe:.2f}", annotation_position="top")
    fig.add_vrect(x0=ci_low, x1=ci_high, fillcolor="rgba(168,85,247,0.1)",
        line_width=0, annotation_text="95% CI")
    fig.update_layout(**CHART_LAYOUT, height=300, title="Bootstrap Sharpe Ratio Distribution",
        xaxis_title="Sharpe Ratio", yaxis_title="Frequency")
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
    fig = go.Figure(go.Scatter(
        x=full_oos.index,
        y=full_oos.values,
        mode="lines",
        line=dict(color="#a855f7", width=2.2),
        fill="tozeroy",
        fillcolor="rgba(168,85,247,0.08)",
        name="Stitched OOS Equity",
    ))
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
        go.Scatter(x=clean_sh.index, y=clean_sh.values, mode="lines", line=dict(color="#00e88f", width=1.8), name="Rolling Sharpe"),
        row=1, col=1,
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
                go.Scatter(x=roll_beta.index, y=roll_beta.values, mode="lines", line=dict(color="#5b7fff", width=1.8), name="Rolling Beta"),
                row=2, col=1,
            )
            fig.add_hline(y=1.0, line_dash="dot", line_color="#ffb347", opacity=0.5, row=2, col=1)

    fig.update_layout(**CHART_LAYOUT, height=420 if has_bench else 260, showlegend=True)
    return fig


# ══════════════════════════════════════════════════════════════════
# INFORMATION COEFFICIENT (IC) ANALYSIS
# ══════════════════════════════════════════════════════════════════


def plot_rolling_ic(ic_results: dict) -> go.Figure:
    """Plot rolling IC for multiple forward horizons."""
    fig = make_subplots(rows=len(ic_results), cols=1, shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[f"{k} Forward IC (avg={v['avg_ic']:.4f}, t={v['t_stat']:.1f})"
                        for k, v in ic_results.items()])

    colors = ["#5b7fff", "#00e88f", "#a855f7"]
    for i, (horizon, data) in enumerate(ic_results.items()):
        ic_s = data["ic_series"]
        # Rolling 20-period average for smoothing
        ic_smooth = ic_s.rolling(20, min_periods=5).mean()

        fig.add_trace(go.Scatter(
            x=ic_s.index, y=ic_s.values, mode="lines",
            line=dict(color=colors[i % 3], width=0.6), opacity=0.3,
            name=f"{horizon} IC (raw)", showlegend=False,
        ), row=i+1, col=1)

        fig.add_trace(go.Scatter(
            x=ic_smooth.index, y=ic_smooth.values, mode="lines",
            line=dict(color=colors[i % 3], width=2),
            name=f"{horizon} IC (20d avg)",
        ), row=i+1, col=1)

        fig.add_hline(y=0, line_dash="solid", line_color="#ff4757", line_width=1,
            opacity=0.5, row=i+1, col=1)
        fig.add_hline(y=data["avg_ic"], line_dash="dash", line_color="#ffb347",
            line_width=1, opacity=0.7, row=i+1, col=1)

    height = max(300, 200 * len(ic_results))
    fig.update_layout(**CHART_LAYOUT, height=height, showlegend=True)
    return fig


# ══════════════════════════════════════════════════════════════════
# FACTOR CORRELATION DIAGNOSTICS
# ══════════════════════════════════════════════════════════════════


def plot_factor_correlation_matrix(corr_matrix: pd.DataFrame) -> go.Figure:
    """Heatmap of factor correlations."""
    labels = corr_matrix.columns.tolist()
    fig = go.Figure(go.Heatmap(
        z=corr_matrix.values,
        x=labels, y=labels,
        colorscale=[[0, "#ff4757"], [0.5, "#12121a"], [1, "#00e88f"]],
        zmid=0, zmin=-1, zmax=1,
        text=np.round(corr_matrix.values, 3),
        texttemplate="%{text}",
        textfont=dict(size=14, family="JetBrains Mono"),
        showscale=True,
        colorbar=dict(title="ρ"),
    ))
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
        fig.add_trace(go.Scatter(
            x=clean.index, y=clean.values, mode="lines",
            line=dict(color=colors[i % 3], width=1.5),
            name=pair_name,
        ))

    fig.add_hline(y=0, line_dash="solid", line_color="#6b6b80", line_width=1, opacity=0.5)
    fig.add_hline(y=0.7, line_dash="dot", line_color="#ff4757", line_width=1, opacity=0.5,
        annotation_text="High correlation danger zone")
    fig.add_hline(y=-0.7, line_dash="dot", line_color="#ff4757", line_width=1, opacity=0.5)

    fig.update_layout(**CHART_LAYOUT, height=320, title="Rolling 60-Day Factor Correlations",
        yaxis_title="Spearman ρ")
    return fig


# ══════════════════════════════════════════════════════════════════
# COST SENSITIVITY ANALYSIS
# ══════════════════════════════════════════════════════════════════


def plot_cost_sensitivity(sensitivity_df: pd.DataFrame, breakeven: float) -> go.Figure:
    """Plot Sharpe ratio as a function of transaction costs."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Sharpe vs. Cost", "Return vs. Cost"])

    # Sharpe curve
    colors = ["#00e88f" if s >= 0 else "#ff4757" for s in sensitivity_df["sharpe"]]
    fig.add_trace(go.Scatter(
        x=sensitivity_df["cost_bps"], y=sensitivity_df["sharpe"],
        mode="lines+markers", line=dict(color="#5b7fff", width=2.5),
        marker=dict(size=8, color=colors, line=dict(width=1, color="#fff")),
        name="Sharpe Ratio",
    ), row=1, col=1)

    fig.add_hline(y=0, line_dash="solid", line_color="#ff4757", line_width=1.5,
        opacity=0.7, row=1, col=1)

    if breakeven < float("inf") and breakeven > 0:
        fig.add_vline(x=breakeven, line_dash="dash", line_color="#ffb347", line_width=1.5,
            annotation_text=f"Breakeven: {breakeven:.0f} bps", row=1, col=1)

    # Return curve
    ret_colors = ["#00e88f" if r >= 0 else "#ff4757" for r in sensitivity_df["total_return_pct"]]
    fig.add_trace(go.Scatter(
        x=sensitivity_df["cost_bps"], y=sensitivity_df["total_return_pct"],
        mode="lines+markers", line=dict(color="#a855f7", width=2.5),
        marker=dict(size=8, color=ret_colors, line=dict(width=1, color="#fff")),
        name="Total Return %",
    ), row=1, col=2)

    fig.add_hline(y=0, line_dash="solid", line_color="#ff4757", line_width=1.5,
        opacity=0.7, row=1, col=2)

    fig.update_xaxes(title_text="Round-Trip Cost (bps)", row=1, col=1)
    fig.update_xaxes(title_text="Round-Trip Cost (bps)", row=1, col=2)
    fig.update_layout(**CHART_LAYOUT, height=350, showlegend=False)
    return fig


# ══════════════════════════════════════════════════════════════════
# CROSS-SECTIONAL LONG-SHORT BACKTEST
# ══════════════════════════════════════════════════════════════════


def plot_long_short_equity(ls_result: dict) -> go.Figure:
    """Plot long-short equity curve with long-only comparison."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=ls_result["ls_equity"].index, y=ls_result["ls_equity"].values,
        mode="lines", line=dict(color="#a855f7", width=2.5),
        fill="tozeroy", fillcolor="rgba(168,85,247,0.06)",
        name="Long-Short (market neutral)",
    ))

    fig.add_trace(go.Scatter(
        x=ls_result["long_equity"].index, y=ls_result["long_equity"].values,
        mode="lines", line=dict(color="#00e88f", width=1.5, dash="dot"),
        name="Long Leg Only",
    ))

    fig.add_hline(y=ls_result["ls_equity"].iloc[0], line_dash="dot",
        line_color="#6b6b80", opacity=0.5)

    fig.update_layout(**CHART_LAYOUT, height=380,
        title="Long-Short Equity Curve (₹) — Tests Signal Quality Independent of Market Direction")
    return fig


def plot_ls_monthly_returns(ls_returns: pd.Series) -> go.Figure:
    """Monthly L/S return bars."""
    monthly = ls_returns.resample("ME").sum() * 100  # log returns sum
    monthly_df = pd.DataFrame({"Month": monthly.index.strftime("%b %Y"), "Return": monthly.values})
    colors = ["#a855f7" if r >= 0 else "#ff4757" for r in monthly_df["Return"]]
    fig = go.Figure(go.Bar(x=monthly_df["Month"], y=monthly_df["Return"],
        marker_color=colors, opacity=0.85))
    fig.update_layout(**CHART_LAYOUT, height=280, title="Monthly Long-Short Returns (%)")
    return fig


# ══════════════════════════════════════════════════════════════════
# UI HELPERS
# ══════════════════════════════════════════════════════════════════

def render_metric_card(label, value, css_class=""):
    return f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value {css_class}">{value}</div>
    </div>
    """


# ══════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════

def main():
    # ── SIDEBAR ──
    with st.sidebar:
        st.markdown('<div class="main-header">◈ QuantEngine v2</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub-header">production-grade strategy lab</div>', unsafe_allow_html=True)
        st.markdown("---")

        mode = st.radio("Mode", ["Single Stock", "Cross-Sectional"], horizontal=True)

        if mode == "Single Stock":
            st.markdown("##### 📌 Select Stock")
            selected_ticker = st.selectbox(
                "Ticker", options=list(STOCK_UNIVERSE.keys()),
                format_func=lambda x: f"{STOCK_UNIVERSE[x]}  ({x.replace('.NS','')})",
                label_visibility="collapsed",
            )
            custom_ticker_raw = st.text_input(
                "Or enter custom NSE symbol",
                placeholder="e.g. HCLTECH or ZOMATO.NS",
            )
            custom_ticker = normalize_nse_ticker(custom_ticker_raw)
            if custom_ticker:
                selected_ticker = custom_ticker
            benchmark_choice = st.selectbox(
                "Benchmark",
                options=["Buy & Hold (Stock)", "Nifty 50 (^NSEI)"],
            )
        else:
            st.markdown("##### 📌 Portfolio Settings")
            universe_preset = st.selectbox("Universe Preset", options=list(UNIVERSE_PRESETS.keys()))
            selected_universe = st.multiselect(
                "Universe Tickers",
                options=list(STOCK_UNIVERSE.keys()),
                default=UNIVERSE_PRESETS[universe_preset],
                format_func=lambda x: x.replace(".NS", ""),
            )
            extra_universe_raw = st.text_input(
                "Extra NSE tickers (comma-separated)",
                placeholder="e.g. HCLTECH, TRENT.NS",
            )
            extra_universe = [
                normalize_nse_ticker(sym) for sym in extra_universe_raw.split(",") if normalize_nse_ticker(sym)
            ]
            cs_universe_tickers = list(dict.fromkeys(selected_universe + extra_universe))
            top_n = st.slider("Top N Stocks", 3, 10, 5)
            port_method = st.selectbox(
                "Weighting Method",
                ["inverse_vol", "equal_weight", "signal_weighted", "min_variance", "risk_parity"],
            )
            max_sector_pct = st.slider("Max Sector Weight (%)", 25, 100, 50, 5) / 100.0
            rank_buffer = st.slider("Rank Hysteresis Buffer", 0, 5, 2)
            run_long_short = st.toggle("Long-Short Backtest", value=True)
            if run_long_short:
                bottom_n = st.slider("Short Bottom N", 3, 10, 5)
                rebal_freq = st.slider("Rebalance Frequency (days)", 5, 60, 20)
            else:
                bottom_n = 5
                rebal_freq = 20
            run_ic = st.toggle("Information Coefficient Analysis", value=True)

        st.markdown("##### 📅 Data Period")
        period = st.select_slider("Period", options=["1y", "2y", "5y"], value="5y", label_visibility="collapsed")

        st.markdown("---")
        st.markdown("##### ⚙️ Strategy Parameters")

        col_a, col_b = st.columns(2)
        with col_a:
            ma_fast = st.number_input("Fast MA", min_value=5, max_value=50, value=20, step=5)
        with col_b:
            ma_slow = st.number_input("Slow MA", min_value=20, max_value=200, value=50, step=10)

        st.markdown("###### Factor Weights")
        wt_mom = st.slider("Momentum", 0.0, 2.0, 1.0, 0.1)
        wt_mr = st.slider("Mean Reversion", 0.0, 2.0, 1.0, 0.1)
        wt_vol = st.slider("Volume Breakout", 0.0, 2.0, 1.0, 0.1)

        st.markdown("---")
        st.markdown("##### 🎛️ Risk Management")
        use_vol_sizing = st.toggle("Vol-Targeted Sizing", value=True)
        if use_vol_sizing:
            target_vol = st.slider("Target Volatility (%)", 5, 30, 15, 1) / 100
            max_position = st.slider("Max Position (%)", 20, 100, 100, 5) / 100
        else:
            target_vol = 0.15
            max_position = 1.0

        regime_aware = st.toggle("Regime-Aware Signals", value=True)
        quality_filter = st.toggle("Quality Gate (Rolling Sharpe)", value=True)

        st.markdown("---")
        st.markdown("##### 💰 Execution & Costs")
        initial_capital = st.number_input("Starting Capital (₹)", value=100000, step=10000)
        slippage = st.number_input("Base Slippage (bps)", value=5, step=1)
        commission = st.number_input("Commission (bps)", value=10, step=1)
        execution_timing = st.selectbox("Execution Timing", ["next_open", "next_close", "same_close"])
        include_nse_charges = st.toggle("Include NSE Statutory Charges", value=False)
        integer_shares = st.toggle("Whole-Share Sizing (NSE Cash)", value=False)
        risk_free_rate = st.slider("Risk-Free Rate (%)", 0.0, 10.0, 6.5, 0.5) / 100.0

        with st.expander("Advanced Engine & Stop Settings"):
            use_wilder_rsi = st.toggle("Wilder EMA RSI", value=True)
            check_intraday_stops = st.toggle("Intraday Low/High Stops", value=True)
            atr_stop_mult_val = st.number_input("ATR Stop-Loss Multiplier (0=off)", min_value=0.0, max_value=6.0, value=2.5, step=0.5)
            trailing_stop_val = st.slider("Trailing Stop (% , 0=off)", 0, 25, 0, 1) / 100.0
            min_hold_days = st.number_input("Min Holding Bars", min_value=0, max_value=60, value=0, step=1)
            max_hold_days_val = st.number_input("Max Holding Bars (0=off)", min_value=0, max_value=252, value=0, step=5)
            exit_mc_threshold = st.number_input("MC Exit Threshold", min_value=0.90, max_value=1.10, value=1.005, step=0.005, format="%.3f")
            rsi_exit = st.number_input("RSI Exit Level", min_value=50, max_value=95, value=70, step=5)
            mc_exit_horizon = st.number_input("MC Exit Horizon (days)", min_value=1, max_value=30, value=5, step=1)
            mc_exit_sims = st.number_input("MC Exit Simulations", min_value=100, max_value=2000, value=500, step=100)
            lookback = st.number_input("Lookback Window (bars)", min_value=20, max_value=120, value=60, step=10)
            random_seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)

        st.markdown("---")
        st.markdown("##### 🔬 Validation")
        run_wf = st.toggle("Walk-Forward Validation", value=False)
        if run_wf:
            wf_folds = st.slider("Number of Folds", 3, 8, 5)
        else:
            wf_folds = 5

        run_sig_test = st.toggle("Statistical Significance Tests", value=True)

        st.markdown("---")
        with st.expander("Strategy Preset (JSON)"):
            uploaded_preset = st.file_uploader("Load Preset JSON", type=["json"], key="preset_upload")
            if uploaded_preset is not None:
                try:
                    loaded_cfg = json.loads(uploaded_preset.getvalue().decode("utf-8"))
                    st.session_state["loaded_preset_v2"] = loaded_cfg
                    st.success("Loaded preset JSON values (applied below).")
                except Exception as exc:
                    st.error(f"Invalid preset JSON: {exc}")

            preset_payload = {
                "period": period,
                "ma_fast": int(ma_fast),
                "ma_slow": int(ma_slow),
                "wt_mom": float(wt_mom),
                "wt_mr": float(wt_mr),
                "wt_vol": float(wt_vol),
                "use_vol_sizing": bool(use_vol_sizing),
                "target_vol": float(target_vol),
                "max_position": float(max_position),
                "regime_aware": bool(regime_aware),
                "quality_filter": bool(quality_filter),
                "initial_capital": float(initial_capital),
                "slippage": int(slippage),
                "commission": int(commission),
                "execution_timing": execution_timing,
                "include_nse_charges": bool(include_nse_charges),
                "integer_shares": bool(integer_shares),
                "risk_free_rate": float(risk_free_rate),
                "use_wilder_rsi": bool(use_wilder_rsi),
                "check_intraday_stops": bool(check_intraday_stops),
                "atr_stop_mult": float(atr_stop_mult_val),
                "trailing_stop_pct": float(trailing_stop_val),
                "min_hold_days": int(min_hold_days),
                "max_hold_days": int(max_hold_days_val),
            }
            st.download_button(
                "Export Preset JSON",
                data=json.dumps(preset_payload, indent=2).encode("utf-8"),
                file_name="quantengine_preset.json",
                mime="application/json",
                use_container_width=True,
            )

        st.markdown("---")
        run_btn = st.button("🚀  Run Strategy", use_container_width=True, type="primary")

    # ── MAIN AREA ──
    st.markdown('<div class="main-header">Quantitative Strategy Engine v2</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-header">NSE Equity · Multi-Factor · Regime-Aware · Walk-Forward Validated</div>', unsafe_allow_html=True)

    if not run_btn and "results_v2" not in st.session_state:
        st.markdown("###")
        st.markdown("""<div class="explain-box-purple">
            <strong>What's New in v2:</strong><br>
            ① <strong>Walk-Forward Validation</strong> — No more overfitting. Rolling OOS testing across multiple folds.<br>
            ② <strong>Vol-Targeted Sizing</strong> — Position size scales with realized volatility to maintain consistent risk.<br>
            ③ <strong>Regime Detection</strong> — Bull/bear/neutral trend classification + volatility regime.<br>
            ④ <strong>Cross-Sectional Mode</strong> — Rank the entire universe, construct weighted portfolios.<br>
            ⑤ <strong>Statistical Significance</strong> — Bootstrap Sharpe CI + permutation test for alpha.<br>
            ⑥ <strong>Execution Cost Model</strong> — Market impact scales with ADV (Almgren-Chriss square-root).<br>
            ⑦ <strong>Enhanced Signals</strong> — Graded factor scores, quality gate, regime scaling.
        </div>""", unsafe_allow_html=True)
        st.markdown("###")
        st.markdown('<div class="section-title">📊 Available Universe</div>', unsafe_allow_html=True)
        cols = st.columns(4)
        for i, (tick, name) in enumerate(STOCK_UNIVERSE.items()):
            with cols[i % 4]:
                st.markdown(f"**{name}**  \n`{tick.replace('.NS','')}`")
        return

    # ══════════════════════════════════════════════════════════
    # SINGLE STOCK MODE
    # ══════════════════════════════════════════════════════════
    if mode == "Single Stock":
        if run_btn:
            # Apply uploaded JSON preset overrides if present
            preset = st.session_state.get("loaded_preset_v2")
            if isinstance(preset, dict):
                ma_fast = int(preset.get("ma_fast", ma_fast))
                ma_slow = int(preset.get("ma_slow", ma_slow))
                wt_mom = float(preset.get("wt_mom", wt_mom))
                wt_mr = float(preset.get("wt_mr", wt_mr))
                wt_vol = float(preset.get("wt_vol", wt_vol))
                use_vol_sizing = bool(preset.get("use_vol_sizing", use_vol_sizing))
                target_vol = float(preset.get("target_vol", target_vol))
                max_position = float(preset.get("max_position", max_position))
                regime_aware = bool(preset.get("regime_aware", regime_aware))
                quality_filter = bool(preset.get("quality_filter", quality_filter))
                initial_capital = float(preset.get("initial_capital", initial_capital))
                slippage = int(preset.get("slippage", slippage))
                commission = int(preset.get("commission", commission))
                execution_timing = str(preset.get("execution_timing", execution_timing))
                include_nse_charges = bool(preset.get("include_nse_charges", include_nse_charges))
                integer_shares = bool(preset.get("integer_shares", integer_shares))
                risk_free_rate = float(preset.get("risk_free_rate", risk_free_rate))
                use_wilder_rsi = bool(preset.get("use_wilder_rsi", use_wilder_rsi))
                check_intraday_stops = bool(preset.get("check_intraday_stops", check_intraday_stops))
                atr_stop_mult_val = float(preset.get("atr_stop_mult", atr_stop_mult_val))
                trailing_stop_val = float(preset.get("trailing_stop_pct", trailing_stop_val))
                min_hold_days = int(preset.get("min_hold_days", min_hold_days))
                max_hold_days_val = int(preset.get("max_hold_days", max_hold_days_val))

            config = BacktestConfig(
                initial_capital=initial_capital,
                target_vol=target_vol,
                max_position_pct=max_position,
                exit_mc_threshold=float(exit_mc_threshold),
                rsi_exit=float(rsi_exit),
                base_slippage_bps=slippage,
                commission_bps=commission,
                use_vol_sizing=use_vol_sizing,
                mc_exit_horizon=int(mc_exit_horizon),
                mc_exit_sims=int(mc_exit_sims),
                lookback=int(lookback),
                random_seed=int(random_seed),
                execution_timing=execution_timing,
                include_nse_charges=include_nse_charges,
                atr_stop_mult=float(atr_stop_mult_val) if atr_stop_mult_val > 0 else None,
                trailing_stop_pct=float(trailing_stop_val) if trailing_stop_val > 0 else None,
                max_hold_days=int(max_hold_days_val) if max_hold_days_val > 0 else None,
                min_hold_days=int(min_hold_days),
                integer_shares=integer_shares,
                check_intraday_stops=check_intraday_stops,
            )

            ticker_label = STOCK_UNIVERSE.get(selected_ticker, selected_ticker)
            with st.spinner(f"Fetching {ticker_label} data..."):
                raw_df = fetch_data(selected_ticker, period)

            if raw_df.empty:
                st.error("Could not fetch data. Check your internet connection or try another ticker.")
                return

            with st.spinner("Computing features, regime & signals..."):
                featured_df = compute_features(raw_df, ma_fast, ma_slow, use_wilder_rsi=use_wilder_rsi)
                featured_df = detect_regime(featured_df)
                signal_df = generate_signals(featured_df, wt_mom, wt_mr, wt_vol,
                    quality_filter=quality_filter, regime_aware=regime_aware)

            if len(signal_df) <= config.lookback + 1:
                st.warning("Not enough bars after feature warm-up for backtesting. Try a longer Data Period or smaller Slow MA.")
                return

            with st.spinner("Running backtest with vol-targeted sizing..."):
                bt_result = run_backtest(signal_df, config)

            with st.spinner("Computing benchmark..."):
                bench_series = None
                if benchmark_choice == "Nifty 50 (^NSEI)":
                    nifty_df = fetch_data(BENCHMARK_TICKER, period)
                    if not nifty_df.empty:
                        common_idx = bt_result["equity"].index.intersection(nifty_df.index)
                        if len(common_idx) > 10:
                            bench_series = nifty_df.loc[common_idx, "Close"].copy()
                if bench_series is None:
                    bench_series = raw_df.loc[bt_result["equity"].index, "Close"].copy()
                bench_equity = bench_series / bench_series.iloc[0] * initial_capital
                bench_returns = bench_equity.pct_change().dropna()

            metrics = compute_metrics(
                bt_result["equity"], initial_capital, bench_returns, risk_free_rate=risk_free_rate,
            )
            strat_returns = bt_result["equity"].pct_change().dropna()

            # Walk-forward
            wf_results = None
            if run_wf:
                with st.spinner(f"Running {wf_folds}-fold walk-forward validation..."):
                    wf_results = run_walk_forward(signal_df, config, n_folds=wf_folds)

            # Significance tests
            sig_results = None
            perm_results = None
            if run_sig_test and len(strat_returns) > 30:
                with st.spinner("Running significance tests (bootstrap + permutation)..."):
                    sig_results = bootstrap_sharpe_ci(
                        strat_returns, risk_free_rate=risk_free_rate, seed=int(random_seed),
                    )
                    perm_results = permutation_test_alpha(
                        strat_returns, bench_returns, seed=int(random_seed),
                    )

            # Factor correlation diagnostics
            with st.spinner("Computing factor correlation diagnostics..."):
                factor_corr = compute_factor_correlations(signal_df)

            # Cost sensitivity analysis
            with st.spinner("Running cost sensitivity analysis (11 cost levels)..."):
                cost_sensitivity = cost_sensitivity_analysis(signal_df, config)
                breakeven_cost = find_breakeven_cost(cost_sensitivity)

            st.session_state["results_v2"] = {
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
                "mode": "single",
            }

        if "results_v2" in st.session_state and st.session_state["results_v2"].get("mode") == "single":
            res = st.session_state["results_v2"]
            signal_df = res["signal_df"]
            bt = res["bt_result"]
            metrics = res["metrics"]
            bench_equity = res["bench_equity"]
            ticker = res["ticker"]
            config = res["config"]

            # ── TOP METRICS ──
            st.markdown('<div class="section-title">📈 Performance Summary</div>', unsafe_allow_html=True)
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
                st.markdown(render_metric_card("Sortino", f"{metrics.get('Sortino Ratio', 0):.2f}", "metric-neutral"), unsafe_allow_html=True)
            with m6:
                st.markdown(render_metric_card("Calmar", f"{metrics.get('Calmar Ratio', 0):.2f}", "metric-neutral"), unsafe_allow_html=True)
            with m7:
                ann_vol = metrics.get("Ann. Volatility (%)", 0)
                st.markdown(render_metric_card("Ann. Vol", f"{ann_vol:.1f}%", "metric-neutral"), unsafe_allow_html=True)
            with m8:
                st.markdown(render_metric_card("Tail Ratio", f"{metrics.get('Tail Ratio', 0):.2f}", "metric-neutral"), unsafe_allow_html=True)

            # Alpha/Beta/IR row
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

            # Cost & Drawdown Duration summary
            cost_col1, cost_col2, cost_col3, cost_col4 = st.columns(4)
            with cost_col1:
                st.markdown(render_metric_card("Total Costs", f"₹{bt['total_costs']:,.0f}", "metric-negative"), unsafe_allow_html=True)
            with cost_col2:
                cost_drag = bt['total_costs'] / config.initial_capital * 100
                st.markdown(render_metric_card("Cost Drag", f"{cost_drag:.2f}%", "metric-negative"), unsafe_allow_html=True)
            with cost_col3:
                st.markdown(render_metric_card("Max DD Days", f"{metrics.get('Max Drawdown Days', 0)}", "metric-neutral"), unsafe_allow_html=True)
            with cost_col4:
                st.markdown(render_metric_card("Avg DD Days", f"{metrics.get('Avg Drawdown Days', 0):.1f}", "metric-neutral"), unsafe_allow_html=True)

            # Baseline comparison controls
            bcol1, bcol2, _ = st.columns([1, 1, 2])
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

            baseline = st.session_state.get("baseline_v2")
            if baseline is not None:
                bm = baseline["metrics"]
                comp_df = pd.DataFrame([
                    {
                        "Run": "Current",
                        "Total Return (%)": metrics.get("Total Return (%)", 0),
                        "CAGR (%)": metrics.get("CAGR (%)", 0),
                        "Sharpe Ratio": metrics.get("Sharpe Ratio", 0),
                        "Max Drawdown (%)": metrics.get("Max Drawdown (%)", 0),
                        "Total Costs (₹)": round(bt["total_costs"], 0),
                    },
                    {
                        "Run": baseline["label"],
                        "Total Return (%)": bm.get("Total Return (%)", 0),
                        "CAGR (%)": bm.get("CAGR (%)", 0),
                        "Sharpe Ratio": bm.get("Sharpe Ratio", 0),
                        "Max Drawdown (%)": bm.get("Max Drawdown (%)", 0),
                        "Total Costs (₹)": round(baseline["total_costs"], 0),
                    },
                ])
                st.dataframe(comp_df, use_container_width=True, hide_index=True)

            st.markdown("###")

            # ── TABS ──
            tabs = st.tabs([
                "📊 Price & Signals",
                "💰 Equity & Drawdown",
                "🌡️ Regime Analysis",
                "🎲 Monte Carlo",
                "🧩 Factor Analysis",
                "🔗 Factor Correlations",
                "💸 Cost Sensitivity",
                "🔬 Walk-Forward",
                "📐 Significance Tests",
                "📋 Trade Log",
                "📖 How It Works",
            ])

            with tabs[0]:
                ticker_title = STOCK_UNIVERSE.get(ticker, ticker)
                fig = plot_candlestick_with_signals(signal_df, bt["signals"],
                    title=f"{ticker_title} — Price Action")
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

            with tabs[2]:
                st.markdown("""<div class="explain-box">
                    <strong>Regime Detection:</strong> The system classifies each day into trend regimes
                    (bull/bear/neutral) based on price vs. slow MA and 60-day returns, and volatility regimes
                    (low/normal/high) based on percentile rank of 20-day realized vol within a 1-year window.
                    Signals are scaled down in bear markets and high-vol environments.
                </div>""", unsafe_allow_html=True)

                st.plotly_chart(plot_regime_timeline(signal_df), use_container_width=True)

                latest = signal_df.iloc[-1]
                trend_cls = {"bull": "regime-bull", "bear": "regime-bear", "neutral": "regime-neutral"}
                vol_cls = {"low_vol": "regime-bull", "normal": "regime-neutral", "high_vol": "regime-bear"}

                st.markdown(f"""
                <div style="display:flex; gap:20px; margin:16px 0;">
                    <div>Current Trend: <span class="{trend_cls.get(latest['trend_regime'], 'regime-neutral')}">{latest['trend_regime'].upper()}</span></div>
                    <div>Vol Regime: <span class="{vol_cls.get(latest['vol_regime'], 'regime-neutral')}">{latest['vol_regime'].upper().replace('_',' ')}</span></div>
                    <div style="color:#6b6b80;">Confidence: {latest['regime_confidence']:.1%}</div>
                </div>
                """, unsafe_allow_html=True)

                # Regime breakdown table
                regime_counts = signal_df["trend_regime"].value_counts()
                r1, r2, r3 = st.columns(3)
                r1.metric("Bull Days", int(regime_counts.get("bull", 0)))
                r2.metric("Neutral Days", int(regime_counts.get("neutral", 0)))
                r3.metric("Bear Days", int(regime_counts.get("bear", 0)))

            with tabs[3]:
                st.markdown("""<div class="explain-box">
                    <strong>Monte Carlo Simulation:</strong> Bootstrapped from historical daily returns.
                    The cone shows probability-weighted ranges of future price paths. Sample paths
                    (thin lines) show individual simulated trajectories. Mean vs. median divergence
                    indicates return distribution skewness.
                </div>""", unsafe_allow_html=True)

                mc_horizon = st.slider("Projection Horizon (days)", 10, 90, 30, key="mc_slider")
                last_price = float(signal_df["Close"].iloc[-1])
                fig_mc = plot_mc_cone(signal_df["returns"].values, last_price, mc_horizon)
                st.plotly_chart(fig_mc, use_container_width=True)

            with tabs[4]:
                st.plotly_chart(plot_factor_heatmap(signal_df), use_container_width=True)

                st.markdown("""<div class="explain-box">
                    <strong>Factor Scores in v2:</strong> Unlike v1's binary on/off, factors now produce
                    <em>graded</em> scores. Momentum gives partial credit for weaker trends. Mean reversion
                    scores scale with RSI depth and Bollinger %B confirmation. Volume scores grade by
                    z-score magnitude. This continuous scoring feeds into cross-sectional ranking.
                </div>""", unsafe_allow_html=True)

                fcol1, fcol2, fcol3 = st.columns(3)
                with fcol1:
                    st.metric("Days Momentum Active", int(signal_df["score_momentum"].gt(0).sum()))
                with fcol2:
                    st.metric("Days Mean Rev. Active", int(signal_df["score_mean_rev"].gt(0).sum()))
                with fcol3:
                    st.metric("Days Volume Active", int(signal_df["score_volume"].gt(0).sum()))
                st.metric("Total BUY Signals Generated", int(signal_df["signal"].sum()))

            with tabs[5]:
                factor_corr = res.get("factor_corr")
                if factor_corr is None:
                    st.info("Factor correlation data not available.")
                else:
                    st.markdown("""<div class="explain-box">
                        <strong>Why This Matters:</strong> If your factors are highly correlated, your "multi-factor"
                        model is really just one bet wearing multiple hats. Ideal factor correlations are near zero
                        or slightly negative — meaning each factor provides independent information. Correlations
                        above ±0.7 mean two factors are essentially redundant.
                    </div>""", unsafe_allow_html=True)

                    corr_col1, corr_col2 = st.columns([1, 1])
                    with corr_col1:
                        st.plotly_chart(plot_factor_correlation_matrix(factor_corr["static"]),
                            use_container_width=True)
                    with corr_col2:
                        st.plotly_chart(plot_rolling_factor_correlations(factor_corr["rolling"]),
                            use_container_width=True)

                    # Interpretation
                    static = factor_corr["static"]
                    max_corr = static.where(np.triu(np.ones(static.shape), k=1).astype(bool)).stack()
                    worst_pair = max_corr.abs().idxmax()
                    worst_val = max_corr.loc[worst_pair]

                    if abs(worst_val) > 0.7:
                        st.markdown(f"""<div class="explain-box-warn">
                            <strong>⚠️ High correlation detected:</strong> {worst_pair[0]} × {worst_pair[1]}
                            has ρ = {worst_val:.3f}. These factors are providing overlapping information.
                            Consider removing one or orthogonalizing them.
                        </div>""", unsafe_allow_html=True)
                    elif abs(worst_val) > 0.4:
                        st.markdown(f"""<div class="explain-box">
                            <strong>Moderate correlation:</strong> {worst_pair[0]} × {worst_pair[1]}
                            has ρ = {worst_val:.3f}. Acceptable but not ideal — some information overlap exists.
                        </div>""", unsafe_allow_html=True)
                    else:
                        st.markdown(f"""<div class="explain-box-purple">
                            <strong>✓ Good factor independence:</strong> Maximum pairwise correlation is
                            ρ = {worst_val:.3f} ({worst_pair[0]} × {worst_pair[1]}).
                            Your factors are providing substantially independent signals.
                        </div>""", unsafe_allow_html=True)

            with tabs[6]:
                cost_sensitivity = res.get("cost_sensitivity")
                breakeven_cost = res.get("breakeven_cost", 0)

                if cost_sensitivity is None or cost_sensitivity.empty:
                    st.info("Cost sensitivity data not available.")
                else:
                    st.markdown("""<div class="explain-box">
                        <strong>What This Shows:</strong> Strategy Sharpe ratio and total return as a function
                        of round-trip transaction costs. The breakeven cost is where Sharpe hits zero — if your
                        real-world costs exceed this, the strategy destroys value. A strategy that breaks even
                        below 20 bps is fragile; above 50 bps is robust.
                    </div>""", unsafe_allow_html=True)

                    st.plotly_chart(plot_cost_sensitivity(cost_sensitivity, breakeven_cost),
                        use_container_width=True)

                    # Breakeven metric
                    be_cls = "metric-positive" if breakeven_cost > 30 else ("metric-neutral" if breakeven_cost > 15 else "metric-negative")
                    be_text = f"{breakeven_cost:.0f} bps" if breakeven_cost < float("inf") else "∞ (always positive)"
                    be_verdict = ("Robust" if breakeven_cost > 50 else
                                  "Acceptable" if breakeven_cost > 25 else
                                  "Fragile" if breakeven_cost > 10 else "Not viable")

                    cs1, cs2, cs3, cs4 = st.columns(4)
                    with cs1:
                        st.markdown(render_metric_card("Breakeven Cost", be_text, be_cls), unsafe_allow_html=True)
                    with cs2:
                        zero_cost_sharpe = cost_sensitivity[cost_sensitivity["cost_bps"] == 0]["sharpe"].values
                        if len(zero_cost_sharpe) > 0:
                            st.markdown(render_metric_card("Zero-Cost Sharpe", f"{zero_cost_sharpe[0]:.2f}", "metric-neutral"), unsafe_allow_html=True)
                    with cs3:
                        st.markdown(render_metric_card("Verdict", be_verdict, be_cls), unsafe_allow_html=True)
                    with cs4:
                        current_cost = slippage + commission
                        current_sharpe = cost_sensitivity[cost_sensitivity["cost_bps"].between(current_cost - 3, current_cost + 3)]["sharpe"].values
                        if len(current_sharpe) > 0:
                            st.markdown(render_metric_card(f"Sharpe @ {current_cost}bps", f"{current_sharpe[0]:.2f}", "metric-neutral"), unsafe_allow_html=True)

                    st.markdown("##### Full Cost Schedule")
                    st.dataframe(cost_sensitivity, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download Cost Sensitivity CSV",
                        data=cost_sensitivity.to_csv(index=False).encode("utf-8"),
                        file_name=f"{ticker.replace('.NS', '')}_cost_sensitivity.csv",
                        mime="text/csv",
                    )

            with tabs[7]:
                wf_results = res.get("wf_results")
                if wf_results is None:
                    st.markdown("""<div class="explain-box-warn">
                        Walk-forward validation is disabled. Enable it in the sidebar to see out-of-sample
                        performance across multiple time folds. This is the most important test for determining
                        if your strategy has real predictive power vs. being overfit to historical data.
                    </div>""", unsafe_allow_html=True)
                elif not wf_results["folds"]:
                    st.warning("Not enough data for walk-forward validation. Try using a longer data period (5y).")
                else:
                    st.markdown("""<div class="explain-box-purple">
                        <strong>Walk-Forward Validation:</strong> The data is split into rolling folds. For each fold,
                        the strategy is evaluated ONLY on the out-of-sample (unseen) portion. If OOS performance is
                        consistently positive, the strategy likely has real edge. If OOS results are erratic or negative,
                        in-sample results are likely overfit.
                    </div>""", unsafe_allow_html=True)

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
                    st.markdown("""<div class="explain-box-warn">
                        Statistical significance tests are disabled. Enable them in the sidebar to check
                        if your Sharpe ratio and alpha are statistically different from zero.
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown("""<div class="explain-box-purple">
                        <strong>Why This Matters:</strong> A positive Sharpe ratio doesn't mean you have alpha —
                        it could be noise. These tests quantify the probability that your results occurred by chance.
                        A p-value < 0.05 means there's less than a 5% chance the result is random.
                    </div>""", unsafe_allow_html=True)

                    # Sharpe bootstrap
                    st.markdown("##### Bootstrap Sharpe Ratio")
                    sig_class = "stat-sig" if sig_results["is_significant"] else "stat-insig"
                    sig_text = "STATISTICALLY SIGNIFICANT (p < 0.05)" if sig_results["is_significant"] else "NOT SIGNIFICANT (p ≥ 0.05)"
                    sig_color = "#00e88f" if sig_results["is_significant"] else "#ff4757"

                    st.markdown(f'<div class="{sig_class}" style="color:{sig_color};">{sig_text} &nbsp;—&nbsp; p = {sig_results["p_value"]:.4f}</div>', unsafe_allow_html=True)

                    bs1, bs2, bs3, bs4 = st.columns(4)
                    bs1.metric("Bootstrap Mean Sharpe", f"{sig_results['sharpe_mean']:.3f}")
                    bs2.metric("95% CI Lower", f"{sig_results['ci_low']:.3f}")
                    bs3.metric("95% CI Upper", f"{sig_results['ci_high']:.3f}")
                    bs4.metric("p-value", f"{sig_results['p_value']:.4f}")

                    st.plotly_chart(plot_sharpe_bootstrap(
                        sig_results["distribution"], sig_results["ci_low"],
                        sig_results["ci_high"], sig_results["sharpe_mean"],
                    ), use_container_width=True)

                    # Permutation test for alpha
                    if perm_results:
                        st.markdown("##### Permutation Test for Alpha")
                        perm_class = "stat-sig" if perm_results["is_significant"] else "stat-insig"
                        perm_text = "ALPHA IS SIGNIFICANT" if perm_results["is_significant"] else "ALPHA NOT SIGNIFICANT"
                        perm_color = "#00e88f" if perm_results["is_significant"] else "#ff4757"

                        st.markdown(f'<div class="{perm_class}" style="color:{perm_color};">{perm_text} &nbsp;—&nbsp; p = {perm_results["p_value"]:.4f} &nbsp;|&nbsp; Observed α = {perm_results["observed_alpha"]:+.3f}%</div>', unsafe_allow_html=True)

            with tabs[9]:
                if bt["trades"]:
                    trade_df = pd.DataFrame(bt["trades"])
                    trade_df["date"] = pd.to_datetime(trade_df["date"]).dt.strftime("%Y-%m-%d")

                    sells = [t for t in bt["trades"] if t["type"] == "SELL"]
                    if sells:
                        wins = len([t for t in sells if t.get("pnl_pct", 0) > 0])
                        losses = len([t for t in sells if t.get("pnl_pct", 0) <= 0])
                        avg_win = np.mean([t["pnl_pct"] for t in sells if t.get("pnl_pct", 0) > 0]) if wins else 0
                        avg_loss = np.mean([t["pnl_pct"] for t in sells if t.get("pnl_pct", 0) <= 0]) if losses else 0
                        avg_hold = np.mean([t.get("hold_days", 0) for t in sells])
                        total_cost_trades = sum(t.get("cost", 0) for t in bt["trades"])

                        tc1, tc2, tc3, tc4 = st.columns(4)
                        tc1.metric("Total Round-Trips", len(sells))
                        tc2.metric("Win / Loss", f"{wins} / {losses}")
                        tc3.metric("Avg Win / Avg Loss", f"{avg_win:+.1f}% / {avg_loss:+.1f}%")
                        tc4.metric("Avg Holding Period", f"{avg_hold:.0f} days")

                        # Regime breakdown of trades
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
                                st.metric(f"{regime.title()} Regime",
                                    f"{avg_pnl:+.2f}% avg ({len(pnls)} trades)")

                    st.dataframe(trade_df, use_container_width=True, hide_index=True)
                    dl1, dl2, _ = st.columns([1, 1, 2])
                    with dl1:
                        st.download_button(
                            "Download Trade Log CSV",
                            data=trade_df.to_csv(index=False).encode("utf-8"),
                            file_name=f"{ticker.replace('.NS', '')}_trades.csv",
                            mime="text/csv",
                        )
                    with dl2:
                        st.download_button(
                            "Download Trade Log JSON",
                            data=trade_df.to_json(orient="records", indent=2).encode("utf-8"),
                            file_name=f"{ticker.replace('.NS', '')}_trades.json",
                            mime="application/json",
                        )
                else:
                    st.info("No trades were executed. Try adjusting the factor weights or MA periods.")

            with tabs[10]:
                st.markdown("""
                <div class="explain-box">
                <strong>🧠 Strategy Logic v2 — What Changed</strong><br><br>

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
                """, unsafe_allow_html=True)

                st.markdown("""
                <div class="explain-box">
                <strong>📊 New Metrics Explained</strong><br><br>

                <strong>Information Ratio:</strong> Active return ÷ tracking error. Measures skill per unit of
                active risk taken. Above 0.5 is good, above 1.0 is exceptional.<br>
                <strong>Tracking Error:</strong> Volatility of the difference between strategy and benchmark returns.<br>
                <strong>Tail Ratio:</strong> 95th percentile gain ÷ 5th percentile loss. > 1 means positive skew.<br>
                <strong>Cost Drag:</strong> Total transaction costs as a percentage of starting capital.
                </div>
                """, unsafe_allow_html=True)

            # Current Signal
            st.markdown("---")
            latest = signal_df.iloc[-1]
            sig_text = "BUY" if latest["signal"] == 1 else "HOLD / FLAT"
            sig_class = "signal-buy" if latest["signal"] == 1 else "signal-hold"

            st.markdown(f"""
            <div style="display:flex; align-items:center; gap:16px; margin-top:8px; flex-wrap:wrap;">
                <span style="font-family:'JetBrains Mono'; color:#6b6b80; font-size:0.8rem;">CURRENT SIGNAL →</span>
                <span class="{sig_class}">{sig_text}</span>
                <span style="color:#6b6b80; font-size:0.8rem;">
                    Score: {latest['signal_strength']:.2f} &nbsp;|&nbsp;
                    RSI: {latest['RSI']:.1f} &nbsp;|&nbsp;
                    Vol: {latest['volatility_20d']*100:.1f}% &nbsp;|&nbsp;
                    Regime: {latest['trend_regime'].upper()}
                </span>
            </div>
            """, unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════
    # CROSS-SECTIONAL MODE
    # ══════════════════════════════════════════════════════════
    elif mode == "Cross-Sectional":
        if run_btn:
            if not cs_universe_tickers:
                st.error("Please select or enter at least one ticker for Cross-Sectional mode.")
                return

            with st.spinner("Fetching data for entire universe..."):
                universe_data = fetch_multi(cs_universe_tickers, period)

            skipped_tickers = [t for t in cs_universe_tickers if t not in universe_data]
            if not universe_data:
                st.error("Could not fetch data for any stocks.")
                return

            with st.spinner(f"Preprocessing and ranking {len(universe_data)} stocks cross-sectionally..."):
                preprocessed = preprocess_universe(
                    universe_data, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                    quality_filter=quality_filter, regime_aware=regime_aware, min_bars=60,
                )
                rank_df = rank_universe_cross_sectional(
                    universe_data, top_n, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                    quality_filter=quality_filter, regime_aware=regime_aware,
                    preprocessed_universe=preprocessed,
                )

            if rank_df.empty:
                st.error("Could not compute rankings.")
                return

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
                )

            # IC Analysis
            ic_results = None
            if run_ic:
                with st.spinner("Computing rolling Information Coefficient across universe..."):
                    ic_results = compute_rolling_ic(
                        universe_data, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                        quality_filter=quality_filter, regime_aware=regime_aware,
                        preprocessed_universe=preprocessed,
                    )

            # Long-Short Backtest
            ls_result = None
            if run_long_short:
                with st.spinner(f"Running long-short backtest (top {top_n} vs bottom {bottom_n})..."):
                    ls_result = run_long_short_backtest(
                        universe_data, ma_fast, ma_slow, (wt_mom, wt_mr, wt_vol),
                        top_n, bottom_n, rebal_freq, initial_capital,
                        quality_filter=quality_filter, regime_aware=regime_aware,
                        cost_bps=slippage + commission, rank_buffer=rank_buffer,
                        preprocessed_universe=preprocessed,
                    )

            st.session_state["results_v2"] = {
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
            }

        if "results_v2" in st.session_state and st.session_state["results_v2"].get("mode") == "cross_sectional":
            res = st.session_state["results_v2"]
            rank_df = res["rank_df"]
            weights = res["weights"]
            top_n_val = res["top_n"]
            alloc_capital = res.get("initial_capital", initial_capital)
            skipped = res.get("skipped_tickers", [])
            if skipped:
                st.warning(f"Skipped tickers (insufficient data or fetch failed): {', '.join(skipped)}")

            st.markdown('<div class="section-title">📊 Cross-Sectional Universe Ranking</div>', unsafe_allow_html=True)

            st.markdown("""<div class="explain-box">
                <strong>How it works:</strong> Every stock in the universe is scored using the same multi-factor
                model (momentum + mean reversion + volume), with regime and quality adjustments. Stocks are
                ranked by signal strength, and the top N are selected for the portfolio with weights determined
                by your chosen method.
            </div>""", unsafe_allow_html=True)

            # Display ranking table with color coding
            display_df = rank_df.copy()
            display_df = display_df[["rank", "name", "price", "signal_strength", "signal",
                "RSI", "volatility", "regime", "vol_regime", "ma_spread",
                "rolling_sharpe", "return_20d"]].copy()
            display_df.columns = ["Rank", "Name", "Price (₹)", "Signal Score", "Signal",
                "RSI", "Vol (%)", "Trend Regime", "Vol Regime", "MA Spread (%)",
                "Rolling Sharpe", "20d Return (%)"]

            st.dataframe(display_df, use_container_width=True, hide_index=True, height=500)
            st.download_button(
                "Download Universe Rankings CSV",
                data=display_df.to_csv(index=False).encode("utf-8"),
                file_name="universe_rankings.csv",
                mime="text/csv",
            )

            # Portfolio allocation
            st.markdown('<div class="section-title">💼 Portfolio Allocation</div>', unsafe_allow_html=True)

            if weights:
                weight_df = pd.DataFrame([
                    {"Stock": STOCK_UNIVERSE.get(t, t), "Ticker": t.replace(".NS", ""),
                     "Sector": STOCK_SECTORS.get(t, "Other"),
                     "Weight (%)": round(w * 100, 1),
                     "Allocation (₹)": round(w * alloc_capital, 0)}
                    for t, w in weights.items()
                ])
                weight_df = weight_df.sort_values("Weight (%)", ascending=False)

                wcol1, wcol2 = st.columns([1, 1])
                with wcol1:
                    st.dataframe(weight_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download Portfolio Allocation CSV",
                        data=weight_df.to_csv(index=False).encode("utf-8"),
                        file_name="portfolio_allocation.csv",
                        mime="text/csv",
                    )
                    sector_df = (
                        weight_df.groupby("Sector", as_index=False)["Weight (%)"].sum()
                        .sort_values("Weight (%)", ascending=False)
                    )
                    st.caption("Sector Exposure")
                    st.dataframe(sector_df, use_container_width=True, hide_index=True)
                with wcol2:
                    fig = go.Figure(go.Pie(
                        labels=weight_df["Ticker"], values=weight_df["Weight (%)"],
                        hole=0.55, marker=dict(
                            colors=["#00e88f", "#5b7fff", "#a855f7", "#ffb347", "#ff4757",
                                    "#00b4d8", "#e8e8ef", "#6b6b80", "#f72585", "#4cc9f0"],
                        ),
                        textfont=dict(family="JetBrains Mono", size=11),
                    ))
                    fig.update_layout(**CHART_LAYOUT, height=350, title=f"Portfolio Weights ({res['port_method']})",
                        showlegend=True)
                    st.plotly_chart(fig, use_container_width=True)

            port_bt = res.get("port_bt")
            if port_bt and "error" not in port_bt:
                pm = dict(port_bt.get("metrics", {}))
                nifty_bench = None
                nifty_df = fetch_data(BENCHMARK_TICKER, period)
                if not nifty_df.empty:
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
                st.markdown("##### Historical Weighted Portfolio Backtest")
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Portfolio Return", f"{pm.get('Total Return (%)', 0):+.1f}%")
                p2.metric("Portfolio Sharpe", f"{pm.get('Sharpe Ratio', 0):.2f}")
                p3.metric("Portfolio Max DD", f"{pm.get('Max Drawdown (%)', 0):.1f}%")
                p4.metric("Rebalances", f"{port_bt.get('n_rebalances', 0)}")
                if "Alpha (ann.)" in pm:
                    pb1, pb2, pb3, pb4 = st.columns(4)
                    pb1.metric("Beta vs Nifty 50", f"{pm.get('Beta', 0):.2f}")
                    pb2.metric("Alpha vs Nifty 50", f"{pm.get('Alpha (ann.)', 0):+.2f}%")
                    pb3.metric("Info Ratio", f"{pm.get('Information Ratio', 0):.2f}")
                    pb4.metric("Max DD Days", f"{pm.get('Max Drawdown Days', 0)}")
                peq_col, pdd_col = st.columns([1, 1])
                with peq_col:
                    st.plotly_chart(plot_equity_curve(port_bt["equity"], nifty_bench), use_container_width=True)
                with pdd_col:
                    st.plotly_chart(plot_drawdown(port_bt["equity"]), use_container_width=True)
                st.plotly_chart(plot_monthly_returns(port_bt["equity"]), use_container_width=True)

            # Regime summary across universe
            st.markdown('<div class="section-title">🌡️ Universe Regime Summary</div>', unsafe_allow_html=True)
            regime_summary = rank_df["regime"].value_counts()
            rc1, rc2, rc3, rc4 = st.columns(4)
            rc1.metric("Bull Stocks", int(regime_summary.get("bull", 0)))
            rc2.metric("Neutral Stocks", int(regime_summary.get("neutral", 0)))
            rc3.metric("Bear Stocks", int(regime_summary.get("bear", 0)))
            rc4.metric("Avg Signal Strength", f"{rank_df['signal_strength'].mean():.3f}")

            # ── INFORMATION COEFFICIENT ──
            ic_results = res.get("ic_results")
            if ic_results and "error" not in ic_results:
                st.markdown('<div class="section-title">📐 Information Coefficient Analysis</div>', unsafe_allow_html=True)

                st.markdown("""<div class="explain-box-purple">
                    <strong>What IC Tells You:</strong> The Information Coefficient is the rank correlation between
                    your signal scores today and actual forward returns. IC > 0.05 with t-stat > 2.0 indicates
                    a statistically exploitable signal. IC > 0.10 is exceptional for daily equity signals.
                    This is the single most important metric for evaluating signal quality.
                </div>""", unsafe_allow_html=True)

                # IC summary metrics
                ic_cols = st.columns(len(ic_results))
                for idx, (horizon, data) in enumerate(ic_results.items()):
                    with ic_cols[idx]:
                        sig_icon = "✓" if data["is_significant"] else "✗"
                        cls = "metric-positive" if data["is_significant"] else "metric-negative"
                        st.markdown(render_metric_card(
                            f"{horizon} IC",
                            f"{data['avg_ic']:.4f}",
                            cls,
                        ), unsafe_allow_html=True)
                        st.caption(f"t = {data['t_stat']:.1f} | Hit rate: {data['hit_rate']:.0f}% | {sig_icon}")

                # IC time series chart
                st.plotly_chart(plot_rolling_ic(ic_results), use_container_width=True)

                # Significance summary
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
                st.markdown('<div class="section-title">📐 Information Coefficient</div>', unsafe_allow_html=True)
                st.warning(f"IC Analysis: {ic_results['error']}")

            # ── LONG-SHORT BACKTEST ──
            ls_result = res.get("ls_result")
            if ls_result and "error" not in ls_result:
                st.markdown('<div class="section-title">⚖️ Long-Short Backtest</div>', unsafe_allow_html=True)

                st.markdown("""<div class="explain-box">
                    <strong>Why Long-Short Matters:</strong> A long-only backtest conflates signal quality with
                    market direction. The long-short test goes long top-ranked stocks and short bottom-ranked stocks,
                    creating a dollar-neutral portfolio. If this generates positive returns, your signal has real
                    cross-sectional predictive power independent of market beta.
                </div>""", unsafe_allow_html=True)

                # L/S metrics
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

                ls5, ls6, ls7, _ = st.columns(4)
                with ls5:
                    st.markdown(render_metric_card("Avg Daily L/S", f"{ls_result['avg_daily_ls_return']:.1f} bps", "metric-neutral"), unsafe_allow_html=True)
                with ls6:
                    st.markdown(render_metric_card("Rebalances", f"{ls_result['n_rebalances']}", "metric-neutral"), unsafe_allow_html=True)

                # Equity curve
                st.plotly_chart(plot_long_short_equity(ls_result), use_container_width=True)
                st.plotly_chart(plot_ls_monthly_returns(ls_result["ls_returns"]), use_container_width=True)

                # Verdict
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

                # Rebalance log
                with st.expander("📋 Rebalance Log (click to expand)"):
                    rebal_df = pd.DataFrame(ls_result["rebalance_log"])
                    rebal_df["longs"] = rebal_df["longs"].apply(lambda x: ", ".join(x))
                    rebal_df["shorts"] = rebal_df["shorts"].apply(lambda x: ", ".join(x))
                    st.dataframe(rebal_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download Rebalance Log CSV",
                        data=rebal_df.to_csv(index=False).encode("utf-8"),
                        file_name="long_short_rebalance_log.csv",
                        mime="text/csv",
                    )

            elif ls_result and "error" in ls_result:
                st.markdown('<div class="section-title">⚖️ Long-Short Backtest</div>', unsafe_allow_html=True)
                st.warning(f"Long-Short: {ls_result['error']}")

    # ── DISCLAIMER ──
    st.markdown("---")
    st.caption(
        "⚠️ **Disclaimer:** This is a research & educational tool — not financial advice. "
        "Past backtest performance does not guarantee future results. Walk-forward validation "
        "and significance tests reduce but do not eliminate overfitting risk. Always do your own due diligence."
    )


if __name__ == "__main__":
    main()
