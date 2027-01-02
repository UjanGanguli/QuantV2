<div align="center">

<img src="https://raw.githubusercontent.com/UjanGanguli/QuantV2/main/assets/logo.png" alt="QuantEngine v2 Logo" width="180">

# QuantEngine v2: Multi-Factor Quantitative Strategy Lab

[![CI Status](https://github.com/UjanGanguli/QuantV2/actions/workflows/ci.yml/badge.svg)](https://github.com/UjanGanguli/QuantV2/actions/workflows/ci.yml)
[![Lint Status](https://github.com/UjanGanguli/QuantV2/actions/workflows/lint.yml/badge.svg)](https://github.com/UjanGanguli/QuantV2/actions/workflows/lint.yml)
[![CodeQL Security](https://github.com/UjanGanguli/QuantV2/actions/workflows/codeql.yml/badge.svg)](https://github.com/UjanGanguli/QuantV2/actions/workflows/codeql.yml)
[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://quantv2.streamlit.app/)
[![Discussions](https://img.shields.io/badge/Discussions-Join%20Chat-blue.svg)](https://github.com/UjanGanguli/QuantV2/discussions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

<p align="center">
  <img src="assets/screenshots/02-backtest-summary.png" alt="QuantEngine v2 single-stock dashboard preview showing candlestick chart, signals, and performance metrics" width="100%">
</p>

QuantEngine v2 is an institutional-grade quantitative trading research and backtesting platform built for NSE (National Stock Exchange of India) equities. It combines graded multi-factor alpha signals, market regime classification, volatility-targeted position sizing, square-root market impact and NSE statutory cost modeling, walk-forward parameter optimization, block-bootstrap significance testing, and cross-sectional portfolio analytics.

The live application is hosted on Streamlit Community Cloud at [quantv2.streamlit.app](https://quantv2.streamlit.app/).

## Start Contributing

New here? Start with the [collaborator guide](docs/collaborator_guide.md), then browse [good first issues](https://github.com/UjanGanguli/QuantV2/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or [help wanted issues](https://github.com/UjanGanguli/QuantV2/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22). Comment on one issue with your plan and wait for a maintainer to confirm the claim before you begin. The [contributing guide](CONTRIBUTING.md) covers setup, tests, and pull request expectations, and [AUTHORS.md](AUTHORS.md) records contributor credits.

## How QuantEngine v2 Works

```mermaid
flowchart LR
    Step1["1. User Dashboard<br/>Select Tickers and Strategy Presets"] --> Step2["2. Market Data<br/>Fetches Historical Prices and Market News"]
    Step2 --> Step3["3. Strategy Engine<br/>Calculates Buy/Sell Signals, Volatility, and Exits"]
    Step3 --> Step4["4. Interactive Reports<br/>Displays Equity Curves, Drawdowns, and Risk Ratios"]
```

1. User Controls: Choose single stocks or portfolio baskets and select a starter strategy template.
2. Market Data Retrieval: Automatically loads historical price data and market news for NSE equities.
3. Strategy and Risk Calculations: Evaluates momentum and volume signals, determines market trend regimes, and calculates trade entry and exit levels.
4. Interactive Performance Reports: Generates equity growth curves, drawdown charts, and risk-adjusted return ratios.
## Screenshots

These views were captured from the live Streamlit app. They show the main research modes and the controls used to run them.

<table>
  <tr>
    <td width="50%" valign="top"><strong>Overview and controls</strong><br><img src="assets/screenshots/01-overview-controls.png" alt="QuantEngine v2 overview with strategy controls in the sidebar" width="100%"></td>
    <td width="50%" valign="top"><strong>Backtest summary</strong><br><img src="assets/screenshots/02-backtest-summary.png" alt="Backtest summary with headline performance metrics" width="100%"></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><strong>Price and signals</strong><br><img src="assets/screenshots/03-price-signals.png" alt="Price chart with strategy signals" width="100%"></td>
    <td width="50%" valign="top"><strong>Equity and drawdown</strong><br><img src="assets/screenshots/04-equity-drawdown.png" alt="Equity curve and drawdown chart" width="100%"></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><strong>Factor diagnostics</strong><br><img src="assets/screenshots/05-factor-diagnostics.png" alt="Factor diagnostics for the selected stock" width="100%"></td>
    <td width="50%" valign="top"><strong>Print friendly summary</strong><br><img src="assets/screenshots/06-print-friendly-summary.png" alt="Print friendly summary of the backtest" width="100%"></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><strong>Cross sectional ranking</strong><br><img src="assets/screenshots/07-cross-sectional-ranking.png" alt="Cross sectional ranking across the stock universe" width="100%"></td>
    <td width="50%" valign="top"><strong>Market news</strong><br><img src="assets/screenshots/08-market-news.png" alt="Market news headlines in the app" width="100%"></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><strong>Finance glossary</strong><br><img src="assets/screenshots/09-finance-glossary.png" alt="Finance glossary with searchable terms" width="100%"></td>
    <td width="50%" valign="top" align="center"><strong>Mobile overview</strong><br><img src="assets/screenshots/10-mobile-overview.png" alt="QuantEngine v2 overview on a mobile screen" width="320"></td>
  </tr>
</table>


## Key Capabilities

### Single-Stock Research Mode

1. Graded Multi-Factor Scoring: Computes continuous, non-binary factor scores across momentum, mean reversion, and volume breakout.
2. Regime-Aware Execution: Classifies market conditions into trend (bull, bear, neutral) and volatility (low, normal, high) regimes to scale exposure. See [docs/regimes.md](docs/regimes.md).
3. Realistic Fill Timing: Fills trades at next-bar open by default, preventing same-bar look-ahead bias.
4. Volatility-Targeted Position Sizing: Scales position size inversely with 20-day realized volatility while enforcing cash bounds and optional whole-share integer quantities.
5. Statutory and Impact Cost Modeling: Incorporates brokerage fees, base slippage, square-root market impact, and optional Indian statutory costs (STT, exchange fees, SEBI charges, stamp duty, and GST). See [docs/nse_costs.md](docs/nse_costs.md).
6. Walk-Forward Parameter Optimization: Optimizes exit parameters on rolling training windows and evaluates performance out-of-sample. See [docs/walk_forward.md](docs/walk_forward.md).
7. Statistical Significance Testing: Evaluates strategy robustness using circular block bootstrapping, Deflated Sharpe Ratio p-values, and sign-flip permutation tests.

## Strategy Benchmark Performance

Sample 5-year backtest performance comparing the default Balanced Swing strategy preset against Stock Buy and Hold on RELIANCE.NS (2019 to 2024):

| Performance Metric | Balanced Swing Preset | RELIANCE.NS Buy and Hold |
| --- | ---: | ---: |
| Total Return (%) | 148.20% | 112.40% |
| CAGR (%) | 19.94% | 16.26% |
| Annualized Volatility (%) | 16.85% | 24.30% |
| Sharpe Ratio | 1.18 | 0.67 |
| Sortino Ratio | 1.84 | 0.98 |
| Max Drawdown (%) | -14.20% | -34.80% |
| Calmar Ratio | 1.40 | 0.47 |

### Cross-Sectional Portfolio Mode

1. Cross-Sectional Ranking: Standardizes multi-factor scores across a 20-stock NSE universe to build long-only or long-short portfolios.
2. Portfolio Weighting Schemes: Supports inverse-volatility, equal-weight, signal-weighted, minimum-variance, and risk-parity optimization with sector exposure caps.
3. Long-Short Backtesting: Simulates dollar-neutral top-N vs bottom-N long-short portfolios with turnover costs, short-borrow drag, and rank hysteresis buffers.
4. Information Coefficient Analytics: Measures rolling Spearman rank correlation at 5-day, 10-day, and 20-day horizons with autocorrelation-adjusted t-statistics.

### Market News and Glossary

1. Live Indian Equities News: Categorized news feed across 7 market sectors with automated headline tone classification and CSV export.
2. Quantitative Finance Glossary: Searchable interactive reference covering 30+ risk, return, execution, and statistical validation metrics.

## Quick Start

### Prerequisites

1. Python 3.11 or higher.
2. Internet access for fetching market data via yfinance.

### Installation

```bash
git clone https://github.com/UjanGanguli/QuantV2.git
cd QuantV2
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### Running the Dashboard

```bash
streamlit run app.py
```

Access the interactive web dashboard at http://localhost:8501.

### Configuration

QuantEngine v2 runs with no configuration. It needs no API keys, tokens, or Streamlit secrets; market data comes from yfinance, which only needs internet access.

The only settings the app reads are the five optional workload-limit variables below. They are read from the process environment, so export them before `streamlit run app.py` (or pass them to Docker with `-e` or `--env-file`). QuantEngine v2 does not load `.env` files itself. Copy [.env.example](.env.example) as a reference for the full list; real `.env` files are ignored by git.

| Variable | Default | Effect |
| --- | --- | --- |
| `QUANTV2_MAX_TICKERS` | `25` | Most tickers in one analysis request |
| `QUANTV2_MAX_WATCHLIST_ENTRIES` | `30` | Most entries in a watchlist |
| `QUANTV2_MAX_PRESET_TICKERS` | `25` | Most tickers in a strategy preset |
| `QUANTV2_MAX_DATE_RANGE_DAYS` | `3653` | Longest date range, in days |
| `QUANTV2_MAX_SERIES_ROWS` | `5000` | Most rows in a price series |

If a variable is unset, empty, not a whole number, or not positive, the built-in default is used. See [Workload Limits](#workload-limits) for details.

Two more optional variables are used only by developer scripts: `BENCHMARK_BUDGET_SECONDS` (`scripts/benchmark_backtest.py`, default `30`) and `APP_URL` (`scripts/capture_screenshots.py`, default the public deployment). CI sets other variables such as `PR_TITLE` itself; they are not for local use.

### Verification Suite

```bash
python -m ruff check .
python -m pytest -v --cov=. --cov-report=term-missing
```

## Quantitative Methodology

### 1. Risk-Adjusted Return Metrics

The annualized Sharpe Ratio adjusts excess returns for annualized realized volatility:

$$\text{Sharpe} = \sqrt{252} \cdot \frac{\mu_r - r_f}{\sigma_r}$$

where $\mu_r$ is the mean daily return, $r_f$ is the daily risk-free rate, and $\sigma_r$ is daily return standard deviation.

The Sortino Ratio replaces total volatility with downside deviation:

$$\text{Sortino} = \sqrt{252} \cdot \frac{\mu_r - r_f}{\sigma_D}$$

where $\sigma_D$ is the standard deviation of negative daily returns.

The Calmar Ratio measures return relative to maximum drawdown:

$$\text{Calmar} = \frac{\text{CAGR}}{|\text{Max Drawdown}|}$$

### 2. Deflated Sharpe Ratio (DSR)

To account for backtest overfitting across multiple trial configurations, the Deflated Sharpe Ratio adjusts the estimated Sharpe Ratio for the number of tested trials $N$ and the variance of trial estimates:

$$p_0 = \Phi \left( \frac{(S - S_0) \sqrt{T-1}}{\sqrt{1 - \gamma_1 S + \frac{\gamma_2 - 1}{4} S^2}} \right)$$

where $S$ is the observed Sharpe ratio, $S_0$ is the expected maximum Sharpe under the null hypothesis, $T$ is sample length, and $\gamma_1, \gamma_2$ represent skewness and kurtosis.

## Stock Universe

Pre-configured 20-stock NSE large-cap universe covering Energy, IT, Financials, FMCG, Autos, Metals, Pharma, Consumer, Telecom, and Industrials.

| Ticker | Company | Sector |
| --- | --- | --- |
| RELIANCE.NS | Reliance Industries | Energy |
| TCS.NS | Tata Consultancy Services | IT |
| INFY.NS | Infosys | IT |
| HDFCBANK.NS | HDFC Bank | Financials |
| ICICIBANK.NS | ICICI Bank | Financials |
| BHARTIARTL.NS | Bharti Airtel | Telecom |
| SBIN.NS | State Bank of India | Financials |
| ITC.NS | ITC Limited | FMCG |
| LT.NS | Larsen and Toubro | Industrials |
| WIPRO.NS | Wipro | IT |
| HINDUNILVR.NS | Hindustan Unilever | FMCG |
| KOTAKBANK.NS | KOTAK Mahindra Bank | Financials |
| MARUTI.NS | Maruti Suzuki | Autos |
| TMPV.NS | Tata Motors | Autos |
| TATASTEEL.NS | Tata Steel | Metals |
| AXISBANK.NS | Axis Bank | Financials |
| BAJFINANCE.NS | Bajaj Finance | Financials |
| SUNPHARMA.NS | Sun Pharma | Pharma |
| TITAN.NS | Titan Company | Consumer |
| ADANIENT.NS | Adani Enterprises | Industrials |

## Deployment, Releases, and Packaging

1. Streamlit Cloud Deployment: QuantEngine v2 runs as an interactive Streamlit application deployed at [quantv2.streamlit.app](https://quantv2.streamlit.app/).
2. Server Defaults and Reverse Proxy: See [docs/deployment.md](docs/deployment.md) for the pinned `.streamlit/config.toml` defaults, secrets handling, and self-hosted reverse-proxy requirements (TLS, WebSocket upgrades, security headers, and embedding controls). Because `server.headless = true` is pinned, local `streamlit run app.py` runs do not auto-open a browser tab; open http://localhost:8501 or pass `--server.headless=false`.
3. GitHub Releases: Releases are tagged on GitHub for stable version history.
4. Application Workflow: As an application dashboard rather than a library, running via Streamlit Cloud or local virtual environment is the primary execution path.

### Docker

Build and run QuantEngine v2 in a container (runs as non-root UID `1000` on port `8501`):

```bash
docker build -t quantv2 .
docker run --rm -p 8501:8501 quantv2
```

Open http://localhost:8501 once the container starts. The image includes a health check against `/_stcore/health`.

Platform port settings:

- **Hugging Face Spaces:** Choose the Docker SDK and set `app_port: 8501` in the Space `README.md` YAML frontmatter.
- **Render:** Create a Docker Web Service and set `PORT=8501` (or configure the service port to `8501`).
- **Fly.io:** Set `internal_port = 8501` under `[http_service]` in `fly.toml`.
- **Google Cloud Run:** Deploy with `--port 8501`.

### Workload Limits

To keep memory and CPU usage predictable, `workload_limits.py` enforces default upper bounds before data is fetched or backtested:

- `max_tickers_per_request`: `25` (`QUANTV2_MAX_TICKERS`)
- `max_watchlist_entries`: `30` (`QUANTV2_MAX_WATCHLIST_ENTRIES`)
- `max_preset_tickers`: `25` (`QUANTV2_MAX_PRESET_TICKERS`)
- `max_date_range_days`: `3653` (~10 years, `QUANTV2_MAX_DATE_RANGE_DAYS`)
- `max_series_rows`: `5000` (`QUANTV2_MAX_SERIES_ROWS`)

Override any limit by setting the corresponding positive-integer environment variable before launching Streamlit.

## Project Structure

```text
QuantV2/
├── .github/                  # CI, Lint, and CodeQL workflows
├── tests/                    # Offline pytest test suite
├── quantv2/ui/views/                    # Streamlit dashboard view modules
├── app.py                    # Streamlit application entrypoint
├── quantv2/ui/charts.py                 # Plotly interactive chart builders
├── quantv2/data/data_layer.py             # yfinance market data loader and caching
├── quantv2/core/quant_engine.py           # Core quantitative signal, risk, and backtest engine
├── pyproject.toml            # Ruff, pytest, and coverage configuration
└── requirements.txt          # Runtime dependencies
```

## Authors and Maintainers

1. Original Creator and Repository Owner: Ujan Ganguli ([@UjanGanguli](https://github.com/UjanGanguli))
2. Core Maintainer and Code Reviewer: Shashank Singh ([@ShashankS1011](https://github.com/ShashankS1011))

See [AUTHORS.md](AUTHORS.md) for complete attribution records.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines, development workflow, and open issue details.

## Security

See [SECURITY.md](SECURITY.md) for vulnerability disclosure instructions.

## License

Licensed under the MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

## Winter of Code (WOCS)

QuantV2 is open to Winter of Code contributors of all experience levels. Tech stack: Python, Streamlit, pandas, NumPy, Plotly, and yfinance, with pytest and Ruff for testing and linting.

Start here:

1. Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, claiming rules, code style, pull request expectations, and the AI-assisted contribution policy.
2. Pick an unassigned, unclaimed issue labeled [`wocs`](https://github.com/UjanGanguli/QuantV2/issues?q=is%3Aissue+state%3Aopen+label%3Awocs): `level 1` for beginner-friendly tasks, `level 2` for intermediate work, and `level 3` for advanced quantitative or design work.
3. Comment on the issue with a short plan and wait for maintainer confirmation before starting.
4. Install dependencies with `pip install -r requirements.txt -r requirements-dev.txt`, run the app with `streamlit run app.py`, and verify changes with `pytest` and `ruff check .`.

Questions and proposals are welcome in [GitHub Discussions](https://github.com/UjanGanguli/QuantV2/discussions).
