# QuantEngine v2 - Multi-Factor Quantitative Strategy Lab

A quantitative trading research and backtesting application built with Streamlit and Plotly for NSE (National Stock Exchange of India) equities. QuantEngine v2 combines graded multi-factor signals, trend and volatility regime detection, volatility-targeted position sizing, square-root market impact and NSE statutory cost modeling, walk-forward parameter optimization, block-bootstrap and HAC significance testing, and cross-sectional portfolio analytics.

## Table of Contents

- [Architecture](#architecture)
- [Key Capabilities](#key-capabilities)
- [Quick Start](#quick-start)
- [Quantitative Methodology](#quantitative-methodology)
- [Dashboard Reference](#dashboard-reference)
- [Configuration Parameters](#configuration-parameters)
- [Performance Metrics](#performance-metrics)
- [Stock Universe](#stock-universe)
- [Project Structure](#project-structure)
- [Security](#security)
- [Disclaimer](#disclaimer)
- [License](#license)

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
    CSSim --> CSView

    NewsFeed --> NewsView
    NewsFeed -->|Stock & Sector News Tab| SSView
```

## Key Capabilities

### Single-Stock Research Mode
- **Graded Multi-Factor Scoring**: Continuous factor scores across momentum, mean reversion, and volume breakout rather than strictly binary triggers.
- **Regime-Aware Execution**: Classifies each trading day into trend and volatility regimes to scale signal strength and dynamically adjust exit thresholds.
- **Next-Bar Execution & Stop Controls**: Supports `next_open` (default), `next_close`, and `same_close` fill timing alongside intraday `Low`/`High` ATR hard stops, trailing stops, minimum holding bars, and maximum holding-bar caps.
- **Whole-Share & Volatility-Targeted Sizing**: Scales position size inversely with 20-day realized volatility while enforcing cash bounds on entry and optional whole-share integer quantities (`integer_shares`) for NSE equity delivery.
- **Execution Cost & NSE Statutory Charges**: Models brokerage commission, base slippage, square-root market impact (`adv * price`), and optional NSE delivery statutory charges (STT, exchange/SEBI fees, buyer stamp duty, and GST).
- **Walk-Forward Optimization**: Performs in-sample parameter grid selection on each training slice and evaluates out-of-sample folds.
- **Statistical Significance Testing**: Runs circular block bootstrap confidence intervals with Deflated Sharpe Ratio p-values and sign-flip permutation tests against Stock Buy & Hold or Nifty 50 (`^NSEI`).
- **Presets, Persistence & Exports**: Built-in 1-click starter strategy templates (`Balanced Swing`, `Momentum Core`, `NSE Cash Conservative`), independent per-mode result state (`results_single_v2` / `results_cs_v2`), Active Run Context banners, JSON preset import/export, and CSV/JSON exports.

### Cross-Sectional Portfolio Mode
- **Customizable Universe Presets & Health Reporting**: Pick sector/basket presets (`UNIVERSE_PRESETS`), customize the 20 pre-configured NSE stocks, add custom NSE tickers, and view warnings for any skipped symbols.
- **Cross-Sectional Standardization**: Combines rule scores with continuous cross-sectional percentile ranks to prevent zero-score ties.
- **Portfolio Optimization & Sector Caps**: Supports `inverse_vol`, `equal_weight`, `signal_weighted`, `min_variance`, and `risk_parity` (using shrunk covariance) with `apply_sector_cap` and sector exposure breakdowns.
- **Historical Weighted & Long-Short Backtests**: Simulates historical rebalanced portfolios for all weighting methods plus dollar-neutral top-N vs. bottom-N long-short portfolios with turnover costs, short-borrow drag, and rank hysteresis buffers.
- **Newey-West HAC Information Coefficient**: Evaluates rolling Spearman rank correlation at 5d, 10d, and 20d forward horizons with autocorrelation-adjusted t-statistics.

### Market News & Category Feed
- **Categorized Financial News**: Browse recent headlines across `India Equities & Indices`, `Banking & Financials`, `IT & Technology`, `Energy, Metals & Autos`, `Pharma & Consumer`, `Global Markets & Macro`, and `Commodities & FX`, with recency filters (`All`, `Last 24h`, `Last 7d`), rule-based headline tone indicators (`Positive`, `Negative`, `Neutral`), custom ticker/keyword filtering, and CSV export.
- **Stock & Sector News Tab**: On-demand headlines directly inside Single-Stock analysis alongside benchmark/backtest tabs.

### Finance Glossary & Jargon Guide
- **Interactive Beginner Guide (`Finance Glossary` Mode)**: Searchable plain-English definitions covering 30+ return, risk/tail, technical indicator, portfolio, statistical validation, and NSE execution terms, with formulas, rules of thumb, examples, and CSV export.

## Quick Start

### Prerequisites
- Python 3.9 or higher (tested on Python 3.11)
- Internet access for retrieving historical OHLCV data via `yfinance`

### Installation

```bash
git clone https://github.com/UjanGanguli/QuantV2.git
cd QuantV2
python -m venv .venv
```

Activate the virtual environment:

On Windows (PowerShell):
```powershell
.venv\Scripts\Activate.ps1
```

On macOS / Linux:
```bash
source .venv/bin/activate
```

Install runtime dependencies (and optional dev tools for testing):
```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### Running the Application

```bash
streamlit run app.py
```

The interactive dashboard will open in your browser at `http://localhost:8501`.

### Running Tests

```bash
python -m ruff check .
python -m py_compile quant_engine.py app.py charts.py data_layer.py views/__init__.py views/helpers.py views/single_stock.py views/cross_sectional.py views/news.py views/glossary.py
python -m pytest -v --cov=. --cov-report=term-missing
```

## Quantitative Methodology

### 1. Feature Engineering (`compute_features`)
Daily corporate-action-adjusted (`auto_adjust=True`) OHLCV series are fetched via `yfinance` and transformed into log returns, dual moving averages (`ma_fast`, `ma_slow`, `ma_spread`), 14-period Wilder EMA RSI (with optional SMA mode), 20d/60d annualized volatility and `vol_regime_ratio`, 20-day volume Z-score and `adv_20d`, 12/26/9 MACD, 20-day Bollinger Bands (`BB_width`, `BB_pctB`), 14-period ATR (`ATR`, `ATR_pct`), 60-day rolling Sharpe, and 60-day return skewness.

### 2. Regime Detection (`detect_regime`)
- **Trend Regime**: `bull` (`Close > ma_slow` and 60d return `> 0`), `bear` (`Close < ma_slow` and 60d return `< 0`), or `neutral`.
- **Volatility Regime**: Rolling 252-day percentile rank of 20d realized volatility (`low_vol` < 25th, `normal` 25th-75th, `high_vol` > 75th).

### 3. Multi-Factor Signal Generation (`generate_signals`)
Each bar receives a graded score across Momentum, Mean Reversion, and Volume Breakout, modulated by the 60-day rolling Sharpe quality gate and trend/volatility regime scaling. In Cross-Sectional mode, `rank_universe_cross_sectional` blends discrete signal strength with cross-sectional percentile ranks across `ma_spread`, `-RSI`, and `vol_z`.

### 4. Execution, Sizing & Exits (`run_backtest`)
- Orders default to `next_open` (`t+1`) execution to prevent same-bar look-ahead bias.
- Position size scales with `target_vol / current_vol` and signal strength, capped at `max_position_pct` and cash-bounded.
- Exits trigger on ATR stop-loss (`ATR_STOP`), trailing stop (`TRAILING_STOP`), max holding bars (`MAX_HOLD`), or - once `min_hold_days` is satisfied - regime-adjusted Monte Carlo terminal wealth percentile (`MONTE_CARLO`) or overbought RSI (`RSI`).

## Dashboard Reference

In **Single Stock** mode, results are organized across 11 tabs:
1. **Price & Signals**: Candlestick chart with MAs, Bollinger Bands, and buy/sell markers.
2. **Equity & Drawdown**: Strategy vs. Stock Buy & Hold or Nifty 50 (`^NSEI`) benchmark, optional pinned Baseline overlay, drawdown curve, top drawdown episodes table, and monthly returns.
3. **Regime Analysis**: Trend and volatility regime timeline with current regime confidence and day counts.
4. **Monte Carlo**: Configurable 10-90 day bootstrapped forward price projection cone.
5. **Factor Analysis**: Factor score heatmap and active-day counts per factor.
6. **Factor Correlations**: Pairwise Spearman correlation matrix and 60-day rolling factor correlations.
7. **Cost Sensitivity**: Sharpe and return sweep across 11 cost levels (0-100 bps), breakeven cost, and CSV export.
8. **Walk-Forward**: Configurable train/test split and objective (`sharpe`, `calmar`, `total_return`), rolling fold out-of-sample equity, selected parameters per fold, Sharpe stability, and summary table.
9. **Significance Tests**: Block-bootstrap Sharpe CI, Deflated Sharpe p-value, and alpha permutation test.
10. **Trade Log**: Round-trip summary, exit-reason breakdown table, regime-level P&L breakdown, and CSV/JSON export.
11. **How It Works**: Built-in strategy and metric documentation.

In **Cross-Sectional** mode, results are organized into four focused tabs (`Universe & Allocation`, `Weighted Portfolio`, `IC & Regimes`, `Long-Short Backtest`):
- Ranked universe table with sector labels and CSV export
- Portfolio allocation weights (`inverse_vol`, `equal_weight`, `signal_weighted`, `min_variance`, `risk_parity`), sector exposure table, 120-day holdings return correlation heatmap, and CSV export
- Historical weighted portfolio backtest equity vs. `Universe Equal-Weight` baseline, top drawdown episodes, summary metrics (including VaR/CVaR and average exposure), `execution_timing` / `include_nse_charges` toggles, optional volatility targeting / regime exposure scaling, and equity/rebalance CSV exports
- Universe regime summary and skipped-ticker warnings
- Rolling Information Coefficient (5d, 10d, 20d) with Newey-West HAC t-statistics
- Dollar-neutral Long-Short backtest with turnover costs, configurable annualized short-borrow cost (`bps/yr`), rank hysteresis buffer, and rebalance log CSV export

## Configuration Parameters

| Parameter | Default | Range / Options | Description |
|-----------|---------|-----------------|-------------|
| Mode | `Single Stock` | `Single Stock`, `Cross-Sectional`, `Market News`, `Finance Glossary` | Analysis, news, or learning workflow |
| Data Period | `5y` | `1y`, `2y`, `5y` or Custom Dates | Historical lookback window or custom start/end dates |
| Fast / Slow MA | `20` / `50` | `5`-`50` / `20`-`200` | Simple moving average windows |
| Factor Weights | `1.0` each | `0.0` - `2.0` | Momentum, Mean Reversion, Volume Breakout |
| Vol-Targeted Sizing | `True` | `True` / `False` | Scale position size by realized volatility |
| Target Volatility / Max Pos | `15%` / `100%` | `5%-30%` / `20%-100%` | Annualized risk target and capital cap |
| Execution Timing | `next_open` | `next_open`, `next_close`, `same_close` | Signal-to-fill execution timing |
| NSE Statutory Charges | `False` | `True` / `False` | Include STT, exchange/SEBI, stamp duty, GST |
| Risk-Free Rate | `6.5%` | `0.0%` - `10.0%` | Annualized rate for Sharpe, Sortino, and Alpha |
| ATR Stop / Trailing Stop | `2.5` / `0%` | `0-6` / `0%-25%` | Stop-loss controls (`0` disables) |
| Min / Max Holding Bars | `0` / `0` | `0-60` / `0-252` | Holding duration bounds (`0` disables) |
| Walk-Forward Split / Objective | `70%` / `sharpe` | `50%-85%` / `sharpe`, `calmar`, `total_return` | Train window fraction and optimization target |
| Weighting Method (CS) | `inverse_vol` | `inverse_vol`, `equal_weight`, `signal_weighted`, `min_variance`, `risk_parity` | Portfolio construction scheme |
| Max Sector Weight (CS) | `50%` | `25%` - `100%` | Maximum aggregate weight per sector |
| Rank Hysteresis Buffer (CS) | `2` | `0` - `5` | Rank buffer to reduce L/S rebalance turnover |
| Short Borrow Cost (CS) | `100 bps/yr` | `0` - `500 bps/yr` | Annualized financing borrow drag on short leg |
| Regime Exposure Scaling (CS) | `False` | `True` / `False` | Scale portfolio exposure by cross-sectional trend regime mix |

## Performance Metrics

- **Return & Growth**: Total Return (%), CAGR (%)
- **Risk & Drawdown**: Annualized Volatility (%), Max Drawdown (%), Max/Avg Drawdown Days, Tail Ratio, VaR (95% / 1d), CVaR (95% / 1d)
- **Risk-Adjusted Ratios**: Sharpe Ratio, Sortino Ratio, Calmar Ratio
- **Trade Statistics**: Daily Win Rate (%), Profit Factor, Total Costs (INR), Cost Drag (%)
- **Benchmark-Relative**: Beta, Annualized Alpha (%), Information Ratio, Tracking Error (%)

## Stock Universe

Pre-configured 20-stock NSE large-cap universe (`STOCK_UNIVERSE` and `STOCK_SECTORS` in `quant_engine.py`), plus custom NSE symbol support in both Single-Stock and Cross-Sectional modes:

| Ticker | Company | Sector | Ticker | Company | Sector |
|--------|---------|--------|--------|---------|--------|
| `RELIANCE.NS` | Reliance Industries | Energy | `HINDUNILVR.NS` | Hindustan Unilever | FMCG |
| `TCS.NS` | Tata Consultancy Services | IT | `KOTAKBANK.NS` | Kotak Mahindra Bank | Financials |
| `INFY.NS` | Infosys | IT | `MARUTI.NS` | Maruti Suzuki | Autos |
| `HDFCBANK.NS` | HDFC Bank | Financials | `TATAMOTORS.NS` | Tata Motors | Autos |
| `ICICIBANK.NS` | ICICI Bank | Financials | `TATASTEEL.NS` | Tata Steel | Metals |
| `BHARTIARTL.NS` | Bharti Airtel | Telecom | `AXISBANK.NS` | Axis Bank | Financials |
| `SBIN.NS` | State Bank of India | Financials | `BAJFINANCE.NS` | Bajaj Finance | Financials |
| `ITC.NS` | ITC Limited | FMCG | `SUNPHARMA.NS` | Sun Pharma | Pharma |
| `LT.NS` | Larsen & Toubro | Industrials | `TITAN.NS` | Titan Company | Consumer |
| `WIPRO.NS` | Wipro | IT | `ADANIENT.NS` | Adani Enterprises | Industrials |

## Project Structure

```text
QuantV2/
├── .streamlit/
│   └── config.toml            # Native Streamlit dark theme configuration
├── .devcontainer/
│   └── devcontainer.json      # Dev container setup with runtime & dev dependencies
├── .github/
│   ├── dependabot.yml         # Weekly pip and GitHub Actions dependency updates
│   └── workflows/
│       ├── ci.yml             # Ruff lint, py_compile, and pytest CI workflow
│       └── codeql.yml         # CodeQL Python security analysis
├── tests/
│   ├── test_app.py            # Mocked data layer, Plotly chart, zero-emoji, and AppTest tests
│   └── test_quant_engine.py   # Offline unit tests for quant_engine
├── app.py                     # Streamlit app entrypoint, sidebar, and preset wiring
├── charts.py                  # Shared Plotly themes and interactive chart builders
├── data_layer.py              # Yahoo Finance data fetching, column guards, and caching
├── quant_engine.py            # Core quantitative signal, risk, backtest, and stats engine
├── views/
│   ├── __init__.py            # View package exports
│   ├── helpers.py             # Metric card rendering helpers
│   ├── single_stock.py        # Single-Stock workflow and dashboard tabs
│   ├── cross_sectional.py     # Cross-Sectional portfolio analytics and L/S views
│   ├── glossary.py            # Beginner-friendly finance and quant glossary view
│   └── news.py                # Stock market and category news views
├── pyproject.toml             # Ruff and pytest project configuration
├── requirements.txt           # Runtime Python dependencies
├── requirements-dev.txt       # Development and testing dependencies
├── SECURITY.md                # Vulnerability reporting policy
├── LICENSE                    # MIT License
├── README.md                  # Project documentation
└── .gitignore                 # Git ignore rules
```

## Security

See [SECURITY.md](SECURITY.md) for supported branches and private vulnerability reporting instructions.

## Disclaimer

This software is intended strictly for quantitative research and educational purposes and does not constitute financial or investment advice. Backtested results are hypothetical, depend on historical market data and cost assumptions, and do not guarantee future performance. Walk-forward validation and statistical significance tests reduce but do not eliminate overfitting and model risk.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
