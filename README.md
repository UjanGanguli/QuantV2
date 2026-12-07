# QuantEngine v2 - Multi-Factor Quantitative Strategy Lab

A quantitative trading research and backtesting application built with Streamlit and Plotly for NSE (National Stock Exchange of India) large-cap equities. QuantEngine v2 combines graded multi-factor signals, trend and volatility regime detection, volatility-targeted position sizing, square-root market impact modeling, walk-forward validation, statistical significance testing, and cross-sectional long-short portfolio analytics.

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
- [Disclaimer](#disclaimer)
- [License](#license)

## Architecture

```text
Market Data (yfinance, 1d OHLCV)
  -> Feature Engineering (Returns, Dual MAs, RSI, Vol, Vol Z-Score, MACD, Bollinger, ATR, Rolling Sharpe, Skew)
    -> Regime Detection (Trend Regime: Bull/Bear/Neutral + Volatility Regime: Low/Normal/High)
      -> Multi-Factor Signal Generation (Graded Momentum + Mean Reversion + Volume + Quality/Regime Scaling)
        -> Single-Stock Mode: Vol-Targeted Backtest + MC Exit + Walk-Forward + Bootstrap/Permutation Tests
        -> Cross-Sectional Mode: Universe Ranking + Portfolio Weighting + Rolling IC + Long-Short Backtest
```

## Key Capabilities

### Single-Stock Research Mode
- **Graded Multi-Factor Scoring**: Continuous factor scores across momentum, mean reversion, and volume breakout rather than strictly binary triggers.
- **Regime-Aware Execution**: Classifies each trading day into trend and volatility regimes to scale signal strength and dynamically tighten or loosen exit thresholds.
- **Volatility-Targeted Position Sizing**: Scales position size inversely with 20-day realized volatility to maintain consistent portfolio risk exposure.
- **Execution Cost & Market Impact Model**: Models fixed brokerage commission, base bid-ask slippage, and square-root market impact using 14-period ATR and 20-day average daily volume (ADV).
- **Vectorized Monte Carlo Exits & Projections**: Uses bootstrapped historical daily returns for both exit checks and forward return cone visualizations.
- **Walk-Forward Validation**: Evaluates out-of-sample performance across rolling folds to help detect parameter overfitting.
- **Statistical Significance Testing**: Runs bootstrap confidence intervals for the Sharpe ratio (2,000 resamples) and sign-flip permutation tests for excess alpha over buy-and-hold (2,000 permutations).
- **Diagnostics**: Factor correlation matrices (static and rolling) and 11-level transaction cost sensitivity analysis with breakeven cost estimation.

### Cross-Sectional Portfolio Mode
- **Universe Ranking**: Scores and ranks all 20 NSE stocks by latest composite signal strength.
- **Portfolio Weighting**: Constructs top-N allocations using `inverse_vol`, `equal_weight`, or `signal_weighted` schemes.
- **Information Coefficient (IC) Analysis**: Computes rolling Spearman rank correlation between signal scores and 5-day, 10-day, and 20-day forward log returns with t-statistics and hit rates.
- **Dollar-Neutral Long-Short Backtest**: Rebalances periodically into equal-weighted long (top-N) and short (bottom-N) legs to isolate cross-sectional predictive power from market beta.

## Quick Start

### Prerequisites
- Python 3.9 or higher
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

Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Application

```bash
streamlit run app.py
```

The interactive dashboard will open in your browser at `http://localhost:8501`.

### Running Tests

```bash
python -m pytest -v
```

## Quantitative Methodology

### 1. Feature Engineering (`compute_features`)
Daily OHLCV series are fetched via `yfinance` (cached for 15 minutes) and transformed into:
- **Log Returns**: Daily log price changes.
- **Dual Moving Averages**: Configurable fast MA (default 20d), slow MA (default 50d), and percentage MA spread.
- **RSI**: 14-period Relative Strength Index.
- **Realized Volatility**: Annualized 20-day and 60-day return volatility, plus the `vol_regime_ratio` (20d / 60d).
- **Volume Metrics**: 20-day volume Z-score (`vol_z`) and 20-day average daily volume (`adv_20d`).
- **MACD**: 12/26/9 EMA MACD line, signal line, and histogram.
- **Bollinger Bands**: 20-day +/- 2 standard deviation bands, band width percentage, and `%B`.
- **ATR**: 14-period Average True Range and `ATR_pct` (ATR as a percentage of close price).
- **Quality & Tail Risk**: 60-day annualized rolling Sharpe ratio and 60-day return skewness.

### 2. Regime Detection (`detect_regime`)
- **Trend Regime**:
  - `bull`: `Close > ma_slow` and 60-day return `> 0`
  - `bear`: `Close < ma_slow` and 60-day return `< 0`
  - `neutral`: all other conditions
- **Volatility Regime** (rolling 252-day percentile rank of 20-day realized volatility):
  - `low_vol`: below the 25th percentile
  - `normal`: 25th to 75th percentile
  - `high_vol`: above the 75th percentile

### 3. Multi-Factor Signal Generation (`generate_signals`)
Each bar receives a composite score from three weighted factors:

| Factor | Condition | Graded Scoring |
|--------|-----------|----------------|
| Momentum | `Close > ma_fast` and `ma_fast > ma_slow` | `1.0 * weight` if `MACD_hist > 0`, `0.5 * weight` otherwise |
| Mean Reversion | `RSI < 35` | `1.0` if `RSI < 25` else `0.6`, multiplied by `1.0` if `BB_pctB < 0.2` else `0.5`, times weight |
| Volume Breakout | `vol_z > 1.5` | `1.0 * weight` if `vol_z > 2.5`, `0.6 * weight` if `vol_z > 1.5` |

When enabled, the raw sum is multiplied by:
- **Quality Gate**: `1.0` if 60-day `rolling_sharpe > 0`, else `0.5`
- **Trend Regime Scale**: `1.0` (bull), `0.7` (neutral), `0.3` (bear)
- **Volatility Regime Scale**: `1.2` (low_vol), `1.0` (normal), `0.6` (high_vol)

A buy signal (`signal = 1`) is triggered when `composite_score >= max(momentum_wt, mean_rev_wt, volume_wt)`.

### 4. Position Sizing & Execution Costs
- **Position Sizing (`compute_position_size`)**: When vol-targeted sizing is enabled, allocation is `(target_vol / realized_vol) * min(signal_strength / 2.0, 1.0)`, capped at `max_position_pct`.
- **Execution Costs (`estimate_execution_cost`)**: Combines brokerage commission (bps), base slippage (bps), and a square-root market impact term proportional to `ATR_pct` and `sqrt(participation_rate)`.

### 5. Exit Logic (`run_backtest`)
Open positions exit when either condition is met:
- **Monte Carlo Exit**: The 80th percentile of 500 bootstrapped 5-day terminal wealth paths falls below the regime-adjusted threshold (`1.005` base, `1.005 * 1.01` in bear, `1.005 * 0.99` in bull).
- **RSI Overbought Exit**: `RSI` exceeds the regime-adjusted threshold (`70` base, `65` in bear, `75` in bull).

## Dashboard Reference

In **Single Stock** mode, results are organized across 11 tabs:
1. **Price & Signals**: Candlestick chart with MAs, Bollinger Bands, and buy/sell markers.
2. **Equity & Drawdown**: Strategy vs. buy-and-hold equity curve, underwater drawdown chart, and monthly return heatmap.
3. **Regime Analysis**: Trend and volatility regime timeline with current regime confidence and day counts.
4. **Monte Carlo**: Configurable 10-90 day bootstrapped forward price projection cone.
5. **Factor Analysis**: Factor score heatmap and active-day counts per factor.
6. **Factor Correlations**: Pairwise static correlation matrix and 60-day rolling factor correlations.
7. **Cost Sensitivity**: Sharpe ratio and return sweep across 11 transaction cost levels (0 to 100 bps) with breakeven cost calculation.
8. **Walk-Forward**: Rolling fold out-of-sample equity curves, Sharpe stability, and fold-by-fold summary table.
9. **Significance Tests**: Bootstrap Sharpe ratio distribution (95% CI, p-value) and alpha permutation test results.
10. **Trade Log**: Round-trip trade metrics, regime-level average P&L breakdown, and full execution table.
11. **How It Works**: Built-in reference explaining the v2 signal, sizing, validation, and metric definitions.

In **Cross-Sectional** mode, the dashboard provides:
- Ranked universe table across all 20 stocks
- Top-N portfolio allocation table and weight breakdown chart
- Universe regime summary
- Rolling Information Coefficient (5d, 10d, 20d) charts and significance verdict
- Dollar-neutral Long-Short backtest equity curve, monthly returns, and rebalance log

## Configuration Parameters

| Parameter | Default | Range / Options | Description |
|-----------|---------|-----------------|-------------|
| Mode | `Single Stock` | `Single Stock`, `Cross-Sectional` | Analysis workflow |
| Data Period | `5y` | `1y`, `2y`, `5y` | Historical lookback window |
| Fast MA | `20` | `5` - `50` | Fast simple moving average window |
| Slow MA | `50` | `20` - `200` | Slow simple moving average window |
| Momentum Weight | `1.0` | `0.0` - `2.0` | Weight for trend/MACD factor |
| Mean Reversion Weight | `1.0` | `0.0` - `2.0` | Weight for RSI/Bollinger factor |
| Volume Breakout Weight | `1.0` | `0.0` - `2.0` | Weight for volume Z-score factor |
| Vol-Targeted Sizing | `True` | `True` / `False` | Scale position size by realized volatility |
| Target Volatility | `15%` | `5%` - `30%` | Annualized volatility target |
| Max Position | `100%` | `20%` - `100%` | Maximum capital allocation cap |
| Regime-Aware Signals | `True` | `True` / `False` | Apply trend and vol regime scaling |
| Quality Gate | `True` | `True` / `False` | Penalize scores when 60d rolling Sharpe <= 0 |
| Starting Capital | `100000` | Numeric (INR) | Initial backtest capital |
| Base Slippage | `5` | Numeric (bps) | One-way slippage assumption |
| Commission | `10` | Numeric (bps) | One-way brokerage commission |
| Walk-Forward Validation | `False` | `True` / `False` | Enable rolling OOS validation (3-8 folds) |
| Statistical Significance Tests | `True` | `True` / `False` | Enable bootstrap Sharpe CI and alpha permutation tests |
| Top N / Bottom N (Cross-Sectional) | `5` / `5` | `3` - `10` | Number of long / short positions |
| Weighting Method (Cross-Sectional) | `inverse_vol` | `inverse_vol`, `equal_weight`, `signal_weighted` | Portfolio construction scheme |
| Rebalance Frequency | `20` | `5` - `60` days | Long-short portfolio rebalancing interval |

## Performance Metrics

- **Return & Growth**: Total Return (%), CAGR (%)
- **Risk & Drawdown**: Annualized Volatility (%), Max Drawdown (%), Tail Ratio
- **Risk-Adjusted Ratios**: Sharpe Ratio, Sortino Ratio, Calmar Ratio
- **Trade Statistics**: Daily Win Rate (%), Profit Factor, Total Costs (INR), Cost Drag (%)
- **Benchmark-Relative**: Beta, Annualized Alpha (%), Information Ratio, Tracking Error (%)

## Stock Universe

Pre-configured NSE large-cap universe (`STOCK_UNIVERSE` in `quant_engine.py`), plus optional custom NSE ticker input in Single Stock mode:

| Ticker | Company | Ticker | Company |
|--------|---------|--------|---------|
| `RELIANCE.NS` | Reliance Industries | `HINDUNILVR.NS` | Hindustan Unilever |
| `TCS.NS` | Tata Consultancy Services | `KOTAKBANK.NS` | Kotak Mahindra Bank |
| `INFY.NS` | Infosys | `MARUTI.NS` | Maruti Suzuki |
| `HDFCBANK.NS` | HDFC Bank | `TATAMOTORS.NS` | Tata Motors |
| `ICICIBANK.NS` | ICICI Bank | `TATASTEEL.NS` | Tata Steel |
| `BHARTIARTL.NS` | Bharti Airtel | `AXISBANK.NS` | Axis Bank |
| `SBIN.NS` | State Bank of India | `BAJFINANCE.NS` | Bajaj Finance |
| `ITC.NS` | ITC Limited | `SUNPHARMA.NS` | Sun Pharma |
| `LT.NS` | Larsen & Toubro | `TITAN.NS` | Titan Company |
| `WIPRO.NS` | Wipro | `ADANIENT.NS` | Adani Enterprises |

## Project Structure

```text
QuantV2/
├── app.py                     # Streamlit UI, data caching, and Plotly visualizations
├── quant_engine.py            # Core quantitative signal, sizing, backtest, and stats engine
├── tests/
│   └── test_quant_engine.py   # Unit tests for quant_engine
├── requirements.txt           # Python package dependencies
├── README.md                  # Project documentation
├── LICENSE                    # MIT License
└── .gitignore                 # Git ignore rules for Python, caches, virtualenvs, and Streamlit
```

## Disclaimer

This software is intended strictly for quantitative research and educational purposes and does not constitute financial or investment advice. Backtested results are hypothetical, depend on historical market data and cost assumptions, and do not guarantee future performance. Walk-forward validation and statistical significance tests reduce but do not eliminate overfitting and model risk.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
