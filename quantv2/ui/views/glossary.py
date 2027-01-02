# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Beginner-friendly finance, trading, and quantitative terminology guide."""

import re
from html import escape
from typing import Dict, List

import pandas as pd
import streamlit as st

from quantv2.ui.views.helpers import dataframe_to_safe_csv_bytes, render_metric_card, safe_filename

GLOSSARY_CATEGORIES: List[str] = [
    "All Topics",
    "Return & Performance",
    "Risk & Drawdown",
    "Benchmark & Factor Stats",
    "Technical Indicators",
    "Execution & NSE Costs",
    "Portfolio & Validation",
]

GLOSSARY_ENTRIES: List[Dict[str, str]] = [
    {
        "term": "Turnover",
        "category": "Execution & NSE Costs",
        "plain_meaning": "How much of the portfolio is bought and sold over a period, so how often positions change.",
        "formula_or_range": "Traded value / portfolio value; higher turnover usually means higher costs.",
        "in_quantengine": "Reported with backtest costs so a strategy that trades often can be compared with one that trades rarely.",
        "example": "Trading Rs. 50,000 of a Rs. 1,00,000 portfolio in a month is about 50% turnover for that month.",
    },
    {
        "term": "Slippage",
        "category": "Execution & NSE Costs",
        "plain_meaning": "The gap between the price expected when a trade was decided and the price actually paid or received.",
        "formula_or_range": "Actual price - expected price, often shown in basis points (bps).",
        "in_quantengine": "Modelled as an execution cost on top of brokerage and taxes in backtests.",
        "example": "Expecting to buy at Rs. 100 but paying Rs. 100.10 is 10 bps of slippage.",
    },
    {
        "term": "Market Impact",
        "category": "Execution & NSE Costs",
        "plain_meaning": "The price move caused by your own order, because a large buy pushes the price up and a large sell pushes it down.",
        "formula_or_range": "Grows with order size compared with the stock's usual traded volume.",
        "in_quantengine": "Part of realistic execution costs for larger orders in less liquid stocks.",
        "example": "A buy order that is large for a thinly traded stock can lift the price before the order finishes.",
    },
    {
        "term": "Gross Exposure",
        "category": "Portfolio & Validation",
        "plain_meaning": "The total size of all positions added together, ignoring whether they are long or short.",
        "formula_or_range": "Sum of absolute position weights; can exceed 100% when long and short positions are combined.",
        "in_quantengine": "Shown for long-short portfolios to show total capital at work.",
        "example": "60% long and 40% short is 100% gross exposure.",
    },
    {
        "term": "Net Exposure",
        "category": "Portfolio & Validation",
        "plain_meaning": "Long exposure minus short exposure, so the overall direction of the portfolio.",
        "formula_or_range": "Long weight - short weight; near 0% is market neutral in size.",
        "in_quantengine": "Shown beside gross exposure for long-short portfolios.",
        "example": "60% long and 40% short is 20% net long exposure.",
    },
    {
        "term": "Beta Neutrality",
        "category": "Portfolio & Validation",
        "plain_meaning": "Balancing long and short positions so the portfolio has little sensitivity to overall market moves.",
        "formula_or_range": "Portfolio beta near 0, weighting each position by its beta, not just its size.",
        "in_quantengine": "Used to judge whether a long-short result comes from stock selection rather than market direction.",
        "example": "A 50% long position with beta 1.2 needs a larger short in a low beta stock to offset it.",
    },
    {
        "term": "Total Return (%)",
        "category": "Return & Performance",
        "plain_meaning": "Overall percentage profit or loss from the starting capital to the ending equity.",
        "formula_or_range": "(Ending Equity / Starting Capital - 1) x 100%",
        "in_quantengine": "Shown at the top of Single-Stock, Weighted Portfolio, and Long-Short backtest summaries.",
        "example": "Growing Rs. 1,00,000 to Rs. 1,45,000 over the backtest equals +45.0% Total Return.",
    },
    {
        "term": "CAGR (Compound Annual Growth Rate)",
        "category": "Return & Performance",
        "plain_meaning": "The smoothed yearly growth rate assuming profits stayed reinvested each year.",
        "formula_or_range": "(End / Start) ^ (1 / Years) - 1; makes 1y and 5y tests comparable.",
        "in_quantengine": "Annualizes strategy equity curves using 252 trading days per year.",
        "example": "Doubling capital (+100%) over 5 years is roughly 14.9% CAGR per year.",
    },
    {
        "term": "Annualized Volatility (%)",
        "category": "Return & Performance",
        "plain_meaning": "How wide daily returns swing up and down over a full year. Higher means a bumpier ride.",
        "formula_or_range": "Daily Return Std Dev x sqrt(252); equities typically range 15% to 35%.",
        "in_quantengine": "Used to measure realized strategy risk and to scale Vol-Targeted Position Sizing.",
        "example": "15% annualized volatility means typical yearly swings stay around +/-15% around the mean.",
    },
    {
        "term": "Sharpe Ratio",
        "category": "Return & Performance",
        "plain_meaning": "Extra return earned above the risk-free rate per unit of total volatility. Higher is better.",
        "formula_or_range": "Ann. Excess Return / Ann. Volatility; > 1.0 good, > 1.5 strong, < 0 losing.",
        "in_quantengine": "Subtracts your Risk-Free Rate slider (default 6.5% India T-bill proxy) before dividing by volatility.",
        "example": "If a strategy returns 18.5% with 12% volatility above a 6.5% risk-free rate, Sharpe = (18.5 - 6.5) / 12 = 1.00.",
    },
    {
        "term": "Sortino Ratio",
        "category": "Return & Performance",
        "plain_meaning": "Like Sharpe Ratio, but penalizes only harmful downside volatility instead of upside spikes.",
        "formula_or_range": "Ann. Excess Return / Downside Volatility; higher than Sharpe when gains skew upward.",
        "in_quantengine": "Reported in Single-Stock, Weighted Portfolio, and Long-Short summaries.",
        "example": "A stock with big upward breakouts and shallow dips can have Sharpe 1.1 and Sortino 1.7.",
    },
    {
        "term": "Calmar Ratio",
        "category": "Return & Performance",
        "plain_meaning": "Annual return (CAGR) divided by the worst historical peak-to-trough drop.",
        "formula_or_range": "CAGR / |Max Drawdown|; > 1.0 means annual growth beats the worst drop.",
        "in_quantengine": "Helps spot strategies that look profitable only after taking huge, scary drawdowns.",
        "example": "20% CAGR with a -10% Max Drawdown gives a Calmar Ratio of 2.0.",
    },
    {
        "term": "Daily Win Rate & Profit Factor",
        "category": "Return & Performance",
        "plain_meaning": "Daily Win Rate is the share of up days; Profit Factor is total rupee gains divided by total losses.",
        "formula_or_range": "Profit Factor > 1.0 is profitable; > 1.5 indicates healthy gain asymmetry.",
        "in_quantengine": "Computed in compute_metrics alongside trade-level Win/Loss breakdown in the Trade Log tab.",
        "example": "Rs. 60,000 gross profits and Rs. 30,000 gross losses yields Profit Factor 2.0.",
    },
    {
        "term": "Maximum Drawdown (%)",
        "category": "Risk & Drawdown",
        "plain_meaning": "The largest percentage loss measured from any prior peak down to a subsequent low before recovery.",
        "formula_or_range": "min(Equity / Cumulative Peak - 1); always <= 0%.",
        "in_quantengine": "Plotted continuously in the Drawdown chart so you can see how painful losing streaks felt.",
        "example": "Falling from Rs. 1,50,000 peak to Rs. 1,20,000 before recovering is a -20.0% Max Drawdown.",
    },
    {
        "term": "Max & Avg Drawdown Days (Underwater Duration)",
        "category": "Risk & Drawdown",
        "plain_meaning": "How many trading days an account stayed below its previous peak before making a new high.",
        "formula_or_range": "Count of consecutive bars where Equity < Peak.",
        "in_quantengine": "A quick crash might last 15 days while a flat sideways slump can keep you underwater for 180+ days.",
        "example": "Max DD Days = 95 means the longest recovery waited 95 trading sessions (~4.5 months).",
    },
    {
        "term": "VaR (Value at Risk, 95% / 1d)",
        "category": "Risk & Drawdown",
        "plain_meaning": "The daily loss threshold exceeded on only the worst 5% of historical trading days.",
        "formula_or_range": "5th percentile of historical daily returns (negative percentage).",
        "in_quantengine": "Shown on Single-Stock, Weighted Portfolio, and Long-Short risk rows.",
        "example": "1-day VaR (95%) = -2.10% means 95% of days lost less than 2.10% (and 5% of days lost more).",
    },
    {
        "term": "CVaR (Conditional VaR / Expected Shortfall)",
        "category": "Risk & Drawdown",
        "plain_meaning": "Average loss on the worst 5% tail days — how bad bad days actually get beyond VaR.",
        "formula_or_range": "Mean of daily returns <= VaR(95%); always <= VaR(95%).",
        "in_quantengine": "Captures sudden crash/gap risk better than volatility or VaR alone.",
        "example": "If VaR is -2.10% and those tail days average -3.40%, CVaR (95%) is -3.40%.",
    },
    {
        "term": "Tail Ratio",
        "category": "Risk & Drawdown",
        "plain_meaning": "Size of your best 5% days compared against the size of your worst 5% days.",
        "formula_or_range": "95th percentile return / |5th percentile return|; > 1.0 is positive skew.",
        "in_quantengine": "Checks whether your strategy cuts losers short and lets big winners run.",
        "example": "95th percentile +3.0% vs 5th percentile -2.0% gives Tail Ratio = 1.50.",
    },
    {
        "term": "Beta",
        "category": "Benchmark & Factor Stats",
        "plain_meaning": "Sensitivity to overall market movements (e.g., Nifty 50 or underlying stock).",
        "formula_or_range": "Cov(Strategy, Benchmark) / Var(Benchmark); Beta = 1.0 moves with the market.",
        "in_quantengine": "Low Beta (< 0.5) shows your signals make money mostly independent of broad market direction.",
        "example": "Beta = 0.40 implies a +10% Nifty rally roughly aligns with +4% passive market contribution.",
    },
    {
        "term": "Alpha (Annualized %)",
        "category": "Benchmark & Factor Stats",
        "plain_meaning": "Yearly return generated beyond what market exposure (Beta) and the risk-free rate explain.",
        "formula_or_range": "(Avg Excess Strategy - Beta x Avg Excess Benchmark) x 252.",
        "in_quantengine": "Tested statistically via the Permutation Test in Tab 9 to verify alpha is not luck.",
        "example": "Beta-adjusted outperformance of +6.5% per year indicates +6.5% annualized alpha.",
    },
    {
        "term": "Information Ratio & Tracking Error",
        "category": "Benchmark & Factor Stats",
        "plain_meaning": "Tracking Error measures how far returns drift from the benchmark; Information Ratio measures active return per unit of that drift.",
        "formula_or_range": "IR = Ann. Active Return / Tracking Error; > 0.5 good, > 1.0 exceptional.",
        "in_quantengine": "Measures benchmark-relative skill when comparing against Nifty 50 or Buy & Hold.",
        "example": "+5% active return with 8% tracking error yields Information Ratio = 0.625.",
    },
    {
        "term": "Simple Moving Average (Fast MA / Slow MA)",
        "category": "Technical Indicators",
        "plain_meaning": "Average closing price over the last N days to smooth out daily noise and spot trend direction.",
        "formula_or_range": "Default Fast MA = 20d (~1 month), Slow MA = 50d (~1 quarter).",
        "in_quantengine": "When Fast MA > Slow MA and price > Fast MA, the graded momentum factor scores positive.",
        "example": "20-day MA crossing above 50-day MA signals strengthening short-term trend.",
    },
    {
        "term": "RSI & Wilder EMA Smoothing",
        "category": "Technical Indicators",
        "plain_meaning": "Relative Strength Index (0 to 100) measures speed of recent gains vs losses to spot oversold dips or overbought peaks.",
        "formula_or_range": "< 30 oversold, > 70 overbought; Wilder EMA weights recent bars smoothly vs equal-weight SMA.",
        "in_quantengine": "Feeds Mean Reversion entry scores (low RSI dips) and optional overbought profit exits.",
        "example": "RSI = 28 with price near lower Bollinger Band triggers a high Mean Reversion score.",
    },
    {
        "term": "ATR (Average True Range)",
        "category": "Technical Indicators",
        "plain_meaning": "Average daily price range in rupees, including overnight gaps between closes and opens.",
        "formula_or_range": "14-day moving average of True Range = max(High-Low, |High-PrevClose|, |Low-PrevClose|).",
        "in_quantengine": "Sets adaptive ATR Stop-Loss levels (e.g., 2.5 x ATR below entry) and liquidity cost spreads.",
        "example": "On a Rs. 1,000 stock with Rs. 20 ATR, a 2.5x ATR stop places the stop Rs. 50 lower at Rs. 950.",
    },
    {
        "term": "Bollinger Bands & %B",
        "category": "Technical Indicators",
        "plain_meaning": "Upper/lower bands placed 2 standard deviations around the 20-day price average; %B shows where price sits inside those bands.",
        "formula_or_range": "%B = 0 at lower band, 0.5 at mid-band, 1.0 at upper band.",
        "in_quantengine": "Confirms stretched mean-reversion pullbacks when %B falls near or below 0.2.",
        "example": "%B = 0.05 means price is hugging the lower volatility band.",
    },
    {
        "term": "MACD Histogram & Volume Z-Score",
        "category": "Technical Indicators",
        "plain_meaning": "MACD tracks moving-average momentum convergence; Volume Z-Score checks if today's trading volume is unusually high vs the last 20 days.",
        "formula_or_range": "Z-Score = (Volume - 20d Mean) / 20d Std; > +1.5 signals unusual institutional volume.",
        "in_quantengine": "Volume Breakout factor requires above-average volume confirmation alongside positive daily return.",
        "example": "Volume Z-Score = +2.2 means trading activity is 2.2 standard deviations above normal.",
    },
    {
        "term": "Regime Detection (Trend & Volatility)",
        "category": "Technical Indicators",
        "plain_meaning": "Automatically labels each trading day as Bull, Bear, or Neutral trend and Low, Normal, or High volatility.",
        "formula_or_range": "Trend uses price vs Slow MA and 60d return; Vol ranks 20d vol vs trailing 1 year.",
        "in_quantengine": "Scales down aggressive signals during Bear trends or High-Vol spikes when Regime-Aware is enabled.",
        "example": "In a Bear + High-Vol regime, weak setups are muted or sized smaller automatically.",
    },
    {
        "term": "Vol-Targeted Position Sizing",
        "category": "Execution & NSE Costs",
        "plain_meaning": "Adjusts how much capital goes into each trade so volatile stocks get smaller allocations and calm stocks get larger ones.",
        "formula_or_range": "Weight = min(Max Position, Target Vol / Realized Stock Vol) x Signal Strength.",
        "in_quantengine": "Keeps portfolio risk consistent across calm consumer staples and volatile metals/autos.",
        "example": "With 15% Target Vol, a 30% volatility stock is sized around 50% capital before signal scaling.",
    },
    {
        "term": "Execution Timing (next_open vs next_close vs same_close)",
        "category": "Execution & NSE Costs",
        "plain_meaning": "Controls when trades fill after today's closing signal so backtests avoid impossible lookahead fills.",
        "formula_or_range": "next_open (default, realistic), next_close (1-day delay), same_close (idealized baseline).",
        "in_quantengine": "Using next_open avoids pretending you knew today's closing indicator and bought at that same close.",
        "example": "Signal appears after Monday 3:30 PM close -> order executes at Tuesday 9:15 AM open.",
    },
    {
        "term": "Slippage, Commission & Square-Root Market Impact",
        "category": "Execution & NSE Costs",
        "plain_meaning": "Trading frictions that reduce live returns vs paper prices: broker fee, bid-ask slippage, and price push from large order size.",
        "formula_or_range": "Basis points (1 bps = 0.01%); Almgren-Chriss impact scales with sqrt(Order Value / ADV).",
        "in_quantengine": "Cost Sensitivity tab sweeps 0 to 100 bps to reveal the exact Breakeven Cost where Sharpe hits 0.",
        "example": "15 bps round-trip means Rs. 150 cost per Rs. 1,00,000 traded, before any market-impact term.",
    },
    {
        "term": "NSE Statutory Charges & Whole-Share Sizing",
        "category": "Execution & NSE Costs",
        "plain_meaning": "Adds real Indian equity delivery taxes/fees (STT, SEBI/exchange fees, stamp duty, GST) and restricts fills to whole integer shares.",
        "formula_or_range": "Delivery STT 0.10% on buy & sell, buyer stamp duty 0.015%, GST 18% on brokerage/exchange fees.",
        "in_quantengine": "Available in Execution & Costs sidebar for live NSE Cash Delivery realism.",
        "example": "With Rs. 50,000 budget and price Rs. 2,340, whole-share sizing buys exactly 21 shares (not 21.367).",
    },
    {
        "term": "Intraday High/Low Stops & Holding Bounds",
        "category": "Execution & NSE Costs",
        "plain_meaning": "Checks whether a day's intraday Low breached your stop price (rather than waiting for close) and enforces min/max holding bars.",
        "formula_or_range": "Stop price = Entry/Trailing Peak - ATR Mult x ATR (or Trailing Stop %).",
        "in_quantengine": "Prevents stops from silently escaping intraday crashes and models realistic stop-out gaps.",
        "example": "Min Hold = 5 prevents premature indicator exits within the first 5 trading sessions.",
    },
    {
        "term": "Cross-Sectional Ranking & Rank Hysteresis",
        "category": "Portfolio & Validation",
        "plain_meaning": "Ranks all stocks in a basket against one another daily; Rank Hysteresis keeps current holdings unless they slip past Top N + Buffer.",
        "formula_or_range": "Percentiles break ties cleanly; Rank Buffer = 2 reduces unnecessary rebalance churn.",
        "in_quantengine": "Powers Universe Ranking, Weighted Portfolio Backtest, and Long-Short Backtest.",
        "example": "With Top 5 and Buffer 2, an existing holding ranked #6 or #7 stays in the portfolio to save brokerage costs.",
    },
    {
        "term": "Weighting Schemes (Inverse Vol, Min Variance, Risk Parity)",
        "category": "Portfolio & Validation",
        "plain_meaning": "Methods to split money across top stocks: equal slices, inversely by stock volatility, or mathematically balancing portfolio variance/risk contributions.",
        "formula_or_range": "Uses Ledoit-Wolf style covariance shrinkage + optional Max Sector Weight caps.",
        "in_quantengine": "Compare weights and sector concentrations interactively in the Universe & Allocation tab.",
        "example": "Max Sector Weight = 40% prevents 4 banking stocks from dominating 80% of the portfolio.",
    },
    {
        "term": "Long-Short Market-Neutral & Short-Borrow Drag",
        "category": "Portfolio & Validation",
        "plain_meaning": "Goes long Top N stocks and short Bottom N stocks so market direction cancels out, isolating pure stock-selection skill minus borrowing cost.",
        "formula_or_range": "Daily L/S return = Long Leg - Short Leg - Turnover Cost - Borrow Fee.",
        "in_quantengine": "If Long-Short stays positive, your factor scores genuinely separate winners from losers.",
        "example": "Even in a flat year for Nifty 50, Top 5 gaining +12% while Bottom 5 gains +2% earns ~+10% spread before costs.",
    },
    {
        "term": "Information Coefficient (IC) & HAC t-statistic",
        "category": "Portfolio & Validation",
        "plain_meaning": "Rank correlation between today's factor score and future 5d/10d/20d returns across stocks; HAC adjusts t-stats for overlapping windows.",
        "formula_or_range": "IC > 0.05 with Newey-West HAC t-stat > 2.0 suggests statistically exploitable skill.",
        "in_quantengine": "Displayed in the IC & Regimes tab of Cross-Sectional mode across 5d, 10d, and 20d horizons.",
        "example": "20d IC = 0.08 with t = 2.6 means higher-scored stocks reliably outperformed lower-scored peers 20 days later.",
    },
    {
        "term": "Walk-Forward Validation & OOS Equity",
        "category": "Portfolio & Validation",
        "plain_meaning": "Optimizes parameters on past training slices and tests strictly on unseen future Out-of-Sample (OOS) slices rolled forward through time.",
        "formula_or_range": "Requires minimum training trades (min_trades) so empty slices do not win selection.",
        "in_quantengine": "Guards against curve-fitting historical parameters; stitches fold curves into continuous OOS equity.",
        "example": "If 4 out of 5 OOS folds earn positive Sharpe (80% consistency), parameters generalize better.",
    },
    {
        "term": "Block Bootstrap, Deflated Sharpe & Permutation Test",
        "category": "Portfolio & Validation",
        "plain_meaning": "Statistical stress tests that resample return blocks and shuffle alpha to measure the chance your Sharpe or Alpha came from random luck.",
        "formula_or_range": "p-value < 0.05 rejects pure chance at 95% confidence.",
        "in_quantengine": "Monte Carlo simulates forward cones; Bootstrap and Permutation quantify statistical significance in Tab 9.",
        "example": "Bootstrap 95% CI [0.42, 1.68] with p = 0.012 shows the strategy's Sharpe is reliably above zero.",
    },
]


def highlight_glossary_match(text: str, query: str) -> str:
    """Safely highlight case-insensitive query matches in glossary text using <mark>."""
    safe_text = escape(text)
    cleaned = query.strip()
    if not cleaned:
        return safe_text
    pattern = re.compile(re.escape(escape(cleaned)), re.IGNORECASE)
    return pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", safe_text)


def handle_finance_glossary_mode(
    search_query: str = "",
    selected_category: str = "All Topics",
) -> None:
    """Render an interactive beginner-friendly finance and quant jargon guide."""
    st.markdown('<div class="section-title">Finance Glossary & Quant Guide</div>', unsafe_allow_html=True)
    st.markdown(
        """<div class="explain-box-purple">
            <strong>New to Trading or Quantitative Finance?</strong> Look up any ratio, indicator,
            cost model, or statistical validation term used in QuantEngine v2 in plain English — with rules of thumb and examples.
        </div>""",
        unsafe_allow_html=True,
    )

    if (
        "w_glossary_topic_pills" not in st.session_state
        or st.session_state["w_glossary_topic_pills"] != selected_category
    ):
        st.session_state["w_glossary_topic_pills"] = (
            selected_category if selected_category in GLOSSARY_CATEGORIES else "All Topics"
        )

    chosen_cat = st.radio(
        "Topic Filter",
        options=GLOSSARY_CATEGORIES,
        horizontal=True,
        key="w_glossary_topic_pills",
        on_change=lambda: st.session_state.update({"w_glossary_topic": st.session_state.get("w_glossary_topic_pills")}),
        label_visibility="collapsed",
    )

    inline_query = st.text_input(
        "Search finance terms, acronyms, or concepts",
        value=search_query,
        placeholder="e.g. Sharpe, VaR, RSI, drawdown, slippage, IC, walk-forward",
        key="w_glossary_search_main",
    )
    q = inline_query.strip().lower()

    filtered = GLOSSARY_ENTRIES
    if chosen_cat != "All Topics":
        filtered = [e for e in filtered if e["category"] == chosen_cat]
    if q:
        filtered = [
            e
            for e in filtered
            if q in e["term"].lower()
            or q in e["category"].lower()
            or q in e["plain_meaning"].lower()
            or q in e["formula_or_range"].lower()
            or q in e["in_quantengine"].lower()
            or q in e["example"].lower()
        ]

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(render_metric_card("Terms Shown", f"{len(filtered)}", "metric-neutral"), unsafe_allow_html=True)
    with k2:
        st.markdown(
            render_metric_card("Total Glossary Terms", f"{len(GLOSSARY_ENTRIES)}", "metric-neutral"),
            unsafe_allow_html=True,
        )
    with k3:
        shown_cats = len({e["category"] for e in filtered})
        st.markdown(render_metric_card("Topics Matched", f"{shown_cats}", "metric-neutral"), unsafe_allow_html=True)

    st.markdown("###")
    if not filtered:
        st.info("No matching finance terms found. Try clearing your search filter or switching to All Topics.")
    else:
        st.download_button(
            "Download Glossary CSV",
            data=build_glossary_csv(),
            file_name=safe_filename("quantengine_finance_glossary.csv"),
            mime="text/csv",
        )
        for entry in filtered:
            with st.container(border=True):
                st.markdown(
                    f"**{highlight_glossary_match(entry['term'], inline_query)}**  ",
                    unsafe_allow_html=True,
                )
                st.caption(f"Topic: {entry['category']}")
                st.markdown(
                    highlight_glossary_match(entry["plain_meaning"], inline_query),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"- **Formula / Rule of Thumb:** {highlight_glossary_match(entry['formula_or_range'], inline_query)}\n"
                    f"- **In QuantEngine v2:** {highlight_glossary_match(entry['in_quantengine'], inline_query)}\n"
                    f"- **Example:** {highlight_glossary_match(entry['example'], inline_query)}",
                    unsafe_allow_html=True,
                )


def build_glossary_csv(entries: List[Dict[str, str]] | None = None) -> bytes:
    """Serialize glossary entries as UTF-8 CSV bytes with standard quoting and one row per term."""
    source = GLOSSARY_ENTRIES if entries is None else entries
    seen_terms: set[str] = set()
    unique_rows: List[Dict[str, str]] = []
    for entry in source:
        term = entry.get("term", "")
        if term in seen_terms:
            continue
        seen_terms.add(term)
        unique_rows.append(
            {
                "term": term,
                "category": entry.get("category", ""),
                "plain_meaning": entry.get("plain_meaning", ""),
                "formula_or_range": entry.get("formula_or_range", ""),
                "in_quantengine": entry.get("in_quantengine", ""),
                "example": entry.get("example", ""),
            }
        )
    export_df = pd.DataFrame(
        unique_rows,
        columns=[
            "term",
            "category",
            "plain_meaning",
            "formula_or_range",
            "in_quantengine",
            "example",
        ],
    )
    return dataframe_to_safe_csv_bytes(export_df, index=False)
