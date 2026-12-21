<div align="center">

<img src="assets/banner.svg" alt="QuantEngine v2 Banner" width="100%">

# QuantEngine v2 - Multi-Factor Quantitative Strategy Lab

[![CI Status](https://github.com/UjanGanguli/QuantV2/actions/workflows/ci.yml/badge.svg)](https://github.com/UjanGanguli/QuantV2/actions/workflows/ci.yml)
[![CodeQL Security](https://github.com/UjanGanguli/QuantV2/actions/workflows/codeql.yml/badge.svg)](https://github.com/UjanGanguli/QuantV2/actions/workflows/codeql.yml)
[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://quantv2.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

A quantitative trading research and backtesting application built with Streamlit and Plotly for NSE (National Stock Exchange of India) equities. QuantEngine v2 combines graded multi-factor signals, trend and volatility regime detection, volatility-targeted position sizing, square-root market impact and NSE statutory cost modeling, walk-forward parameter optimization, block-bootstrap and HAC significance testing, and cross-sectional portfolio analytics.

## Table of Contents

1. Architecture
2. Key Capabilities
3. Quick Start
4. Quantitative Methodology
5. Dashboard Reference
6. Configuration Parameters
7. Performance Metrics
8. Stock Universe
9. Project Structure
10. Authors and Maintainers
11. Contributing
12. Citation and Attribution
13. Security
14. Disclaimer
15. License

## Architecture

```mermaid
flowchart TB
    User["User Browser<br/>Streamlit UI at localhost:8501"]

    subgraph App["Application Shell & State (app.py)"]
        Sidebar["Sidebar Controls<br/>Starter Presets | MA & Factor Weights | Risk & Exits | Walk-Forward & JSON"]
        State["Session State & Persistence<br/>results_single_v2 | results_cs_v2 | Pinned Baseline"]
        Router["Mode Router"]
    end

    subgraph Data["Market Data & News Layer (data_layer.py)"]
        OHLCV["yfinance OHLCV Loader<br/>Single Ticker + Nifty 50 Benchmark (^NSEI) + Batch Universe"]
        NewsFeed["yfinance News Fetcher<br/>7 Category Feeds + Ticker Headlines + Tone & Recency"]
    end

    subgraph Engine["Quantitative Engine (quant_engine.py)"]
        Features["compute_features<br/>Returns, Dual MAs, Wilder RSI, Vol Ratio, MACD, BB, ATR, Roll Sharpe, Skew"]
        Regime["detect_regime<br/>Trend (Bull/Neutral/Bear) + Volatility (Low/Normal/High)"]
        Signals["generate_signals<br/>Graded Momentum, Mean Reversion, Volume Breakout, Quality Gate"]

        subgraph SingleEngine["Single-Stock Execution & Validation"]
            Backtest["run_backtest<br/>Vol Sizing, Whole Shares, next_open Fills, NSE & Impact Costs, ATR/Trailing/Hold Exits"]
            Validation["Validation & Diagnostics<br/>Walk-Forward (Sharpe/Calmar/Return) | Cost Sweep | Block Bootstrap & Perm Tests | Top Drawdowns"]
        end

        subgraph CrossEngine["Cross-Sectional Ranking & Portfolio Engine"]
            Rank["preprocess_universe & rank_universe_cross_sectional<br/>Blended Factor Score + Cross-Sectional Percentile Ranks"]
            Optimize["construct_portfolio_weights & apply_sector_cap<br/>inverse_vol, equal_weight, signal_weighted, min_variance, risk_parity"]
            CSSim["Backtests & Alpha Decay<br/>Weighted Portfolio Backtest | Long-Short + Borrow Drag | Rolling IC (Newey-West HAC)"]
        end
    end

    subgraph Views["Presentation Layer (charts.py & views/)"]
        SSView["views/single_stock.py<br/>11 Dashboard Tabs: Signals, Equity/Drawdown, Regime, MC Cone, Factors, Cost, WF, Significance, Trades, Guide"]
        CSView["views/cross_sectional.py<br/>4 Focused Tabs: Ranked Allocation & Correlation Heatmap, Weighted vs Equal-Weight, IC & Regimes, L/S Logs"]
        NewsView["views/news.py<br/>7 Market News Categories, Custom Ticker Search, Tone Badges & CSV Export"]
        GlossaryView["views/glossary.py<br/>Searchable Finance & Quant Glossary (30+ Terms) + CSV Export"]
    end

    User --> Sidebar
    Sidebar --> State
    State --> Router

    Router -->|Single Stock| OHLCV
    Router -->|Cross-Sectional| OHLCV
    Router -->|Market News| NewsFeed
    Router -->|Finance Glossary| GlossaryView

    OHLCV --> Features
    Features --> Regime
    Regime --> Signals

    Signals --> Backtest
    Backtest --> Validation
    Backtest --> SSView
    Validation --> SSView

    Signals --> Rank
    Rank --> Optimize
    Optimize --> CSSim
    Rank --> CSSim

    NewsFeed --> NewsView
    NewsFeed -->|Stock & Sector News Tab| SSView
```

## Key Capabilities

### Single-Stock Research Mode

1. Graded Multi-Factor Scoring: Continuous factor scores across momentum, mean reversion, and volume breakout rather than strictly binary triggers.
2. Regime-Aware Execution: Classifies each trading day into trend and volatility regimes to scale signal strength and dynamically adjust exit thresholds.
3. Next-Bar Execution and Stop Controls: Supports next_open (default), next_close, and same_close fill timing alongside intraday Low and High ATR hard stops, trailing stops, minimum holding bars, and maximum holding-bar caps.
4. Whole-Share and Volatility-Targeted Sizing: Scales position size inversely with 20-day realized volatility while enforcing cash bounds on entry and optional whole-share integer quantities for NSE equity delivery.
5. Execution Cost and NSE Statutory Charges: Models brokerage commission, base slippage, square-root market impact, and optional NSE delivery statutory charges (STT, exchange and SEBI fees, buyer stamp duty, and GST).
6. Walk-Forward Optimization: Performs in-sample parameter grid selection on each training slice and evaluates out-of-sample folds.
7. Statistical Significance Testing: Runs circular block bootstrap confidence intervals with Deflated Sharpe Ratio p-values and sign-flip permutation tests against Stock Buy and Hold or Nifty 50.
8. Presets, Persistence and Exports: Built-in starter strategy templates, independent per-mode result states, Active Run Context banners, JSON preset import and export, and CSV and JSON exports.

### Cross-Sectional Portfolio Mode

1. Customizable Universe Presets and Health Reporting: Pick sector and basket presets, customize pre-configured NSE stocks, add custom NSE tickers, and view warnings for skipped symbols.
2. Cross-Sectional Standardization: Combines rule scores with continuous cross-sectional percentile ranks to prevent zero-score ties.
3. Portfolio Optimization and Sector Caps: Supports inverse_vol, equal_weight, signal_weighted, min_variance, and risk_parity using shrunk covariance with sector exposure breakdowns.
4. Historical Weighted and Long-Short Backtests: Simulates historical rebalanced portfolios for all weighting methods plus dollar-neutral top-N vs bottom-N long-short portfolios with turnover costs, short-borrow drag, and rank hysteresis buffers.
5. Newey-West HAC Information Coefficient: Evaluates rolling Spearman rank correlation at 5-day, 10-day, and 20-day forward horizons with autocorrelation-adjusted t-statistics.

### Market News and Category Feed

1. Categorized Financial News: Browse recent headlines across India Equities and Indices, Banking and Financials, IT and Technology, Energy, Metals and Autos, Pharma and Consumer, Global Markets and Macro, and Commodities and FX, with recency filters, rule-based tone indicators, custom ticker filtering, and CSV export.
2. Stock and Sector News Tab: On-demand headlines directly inside Single-Stock analysis alongside benchmark and test tabs.

### Finance Glossary and Jargon Guide

1. Interactive Beginner Guide: Searchable plain-English definitions covering 30+ return, risk and tail, technical indicator, portfolio, statistical validation, and NSE execution terms, with formulas, rules of thumb, examples, and CSV export.

## Quick Start

### Prerequisites

- Python 3.11 or higher
- Internet access for retrieving historical OHLCV data via yfinance

### Installation

```bash
git clone https://github.com/UjanGanguli/QuantV2.git
cd QuantV2
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### Running the Application

```bash
streamlit run app.py
```

The interactive dashboard will open in your browser at http://localhost:8501.

### Running Tests

```bash
python -m ruff check .
python -m pytest -v --cov=. --cov-report=term-missing
```

## Quantitative Methodology

1. Feature Engineering: Daily corporate-action-adjusted OHLCV series are transformed into log returns, dual moving averages, Wilder RSI, volatility measures, volume Z-scores, MACD, Bollinger Bands, ATR, rolling Sharpe, and skewness.
2. Regime Detection: Trend regime (bull, bear, neutral) and volatility regime (low_vol, normal, high_vol) classification.
3. Multi-Factor Signal Generation: Graded scoring modulated by rolling Sharpe quality gates and regime scaling.
4. Execution, Sizing and Exits: Next-bar execution, vol-targeted sizing, and multi-control exits.

## Dashboard Reference

- Single Stock Mode features 11 comprehensive analysis tabs.
- Cross-Sectional Mode features 4 specialized portfolio allocation and backtesting tabs.

## Project Structure

Modular organization separating data ingestion, core quantitative calculations, chart rendering, and Streamlit view layers.

## Authors and Maintainers

- Original Creator and Owner: Ujan Ganguli
- Core Maintainer and Code Reviewer: Shashank Singh

## Contributing

See CONTRIBUTING.md for development workflow and issue contribution guidelines.

## Security

See SECURITY.md for vulnerability reporting guidelines.

## License

Licensed under the MIT License. See LICENSE and NOTICE for full terms.
