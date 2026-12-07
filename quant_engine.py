"""
Core quantitative strategy engine for NSE equities.

Provides pure-Python/NumPy/Pandas/SciPy functions for feature engineering,
regime detection, multi-factor signal scoring, volatility-targeted sizing,
execution cost modeling, event-driven and cross-sectional backtesting,
walk-forward validation, and statistical significance testing.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats as sp_stats


# ------------------------------------------------------------------
# STOCK UNIVERSE
# ------------------------------------------------------------------

STOCK_UNIVERSE: Dict[str, str] = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "BHARTIARTL.NS": "Bharti Airtel",
    "SBIN.NS": "State Bank of India",
    "ITC.NS": "ITC Limited",
    "LT.NS": "Larsen & Toubro",
    "WIPRO.NS": "Wipro",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "MARUTI.NS": "Maruti Suzuki",
    "TATAMOTORS.NS": "Tata Motors",
    "TATASTEEL.NS": "Tata Steel",
    "AXISBANK.NS": "Axis Bank",
    "BAJFINANCE.NS": "Bajaj Finance",
    "SUNPHARMA.NS": "Sun Pharma",
    "TITAN.NS": "Titan Company",
    "ADANIENT.NS": "Adani Enterprises",
}


def normalize_nse_ticker(symbol: str) -> str:
    """Normalize a user-entered ticker symbol to Yahoo Finance NSE format."""
    cleaned = symbol.strip().upper()
    if not cleaned:
        return ""
    if "." not in cleaned:
        return f"{cleaned}.NS"
    return cleaned


# ------------------------------------------------------------------
# FEATURE ENGINEERING
# ------------------------------------------------------------------

def compute_features(
    df: pd.DataFrame,
    ma_fast: int = 20,
    ma_slow: int = 50,
    rsi_window: int = 14,
) -> pd.DataFrame:
    """
    Compute technical, volatility, liquidity, and quality features from OHLCV data.

    Features computed:
    1. Log returns
    2. Dual moving averages and spread
    3. RSI (momentum oscillator)
    4. Realized volatility (20d and 60d annualized) and vol regime ratio
    5. Volume Z-score and 20d average daily volume
    6. MACD, signal line, and histogram
    7. Bollinger Bands, width, and %B
    8. Average True Range (14-period) and ATR%
    9. Rolling 60-day annualized Sharpe ratio
    10. Rolling 60-day return skewness
    """
    out = df.copy()

    # Log returns
    out["returns"] = np.log(out["Close"] / out["Close"].shift(1))

    # Moving averages
    out["ma_fast"] = out["Close"].rolling(ma_fast).mean()
    out["ma_slow"] = out["Close"].rolling(ma_slow).mean()
    out["ma_spread"] = (out["ma_fast"] - out["ma_slow"]) / out["ma_slow"] * 100

    # RSI
    delta = out["Close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(rsi_window).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(rsi_window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["RSI"] = np.where(loss == 0, 100.0, 100.0 - (100.0 / (1.0 + rs)))

    # Realized volatility — dual horizon
    out["volatility_20d"] = out["returns"].rolling(20).std() * np.sqrt(252)
    out["volatility_60d"] = out["returns"].rolling(60).std() * np.sqrt(252)
    out["volatility"] = out["volatility_20d"]

    # Vol regime ratio (>1 means short-term vol expanding relative to 60d)
    out["vol_regime_ratio"] = out["volatility_20d"] / out["volatility_60d"].replace(0.0, np.nan)

    # Volume Z-score
    vol_mean = out["Volume"].rolling(20).mean()
    vol_std = out["Volume"].rolling(20).std().replace(0.0, np.nan)
    out["vol_z"] = (out["Volume"] - vol_mean) / vol_std

    # MACD
    ema12 = out["Close"].ewm(span=12, adjust=False).mean()
    ema26 = out["Close"].ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_hist"] = out["MACD"] - out["MACD_signal"]

    # Bollinger Bands
    bb_ma = out["Close"].rolling(20).mean()
    bb_std = out["Close"].rolling(20).std()
    out["BB_upper"] = bb_ma + 2 * bb_std
    out["BB_lower"] = bb_ma - 2 * bb_std
    out["BB_width"] = (out["BB_upper"] - out["BB_lower"]) / bb_ma.replace(0.0, np.nan) * 100
    bb_range = (out["BB_upper"] - out["BB_lower"]).replace(0.0, np.nan)
    out["BB_pctB"] = (out["Close"] - out["BB_lower"]) / bb_range

    # Average True Range (14-period)
    high_low = out["High"] - out["Low"]
    high_close = (out["High"] - out["Close"].shift(1)).abs()
    low_close = (out["Low"] - out["Close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    out["ATR"] = true_range.rolling(14).mean()
    out["ATR_pct"] = out["ATR"] / out["Close"].replace(0.0, np.nan) * 100

    # Rolling 60-day Sharpe (quality filter)
    ret_std_60 = out["returns"].rolling(60).std().replace(0.0, np.nan)
    out["rolling_sharpe"] = (out["returns"].rolling(60).mean() / ret_std_60) * np.sqrt(252)

    # Rolling 60-day skewness (tail risk)
    out["return_skew"] = out["returns"].rolling(60).skew()

    # Average daily volume (shares)
    out["adv_20d"] = out["Volume"].rolling(20).mean()

    out.dropna(inplace=True)
    return out


# ------------------------------------------------------------------
# REGIME DETECTION
# ------------------------------------------------------------------

@dataclass
class RegimeState:
    """Snapshot of trend regime, volatility regime, and classification confidence."""
    label: str
    vol_regime: str
    confidence: float


def detect_regime(df: pd.DataFrame, lookback: int = 60) -> pd.DataFrame:
    """
    Multi-dimensional trend and volatility regime classification.

    Trend regime:
      - bull: Close > ma_slow and 60d return > 0
      - bear: Close < ma_slow and 60d return < 0
      - neutral: all other states

    Volatility regime (rolling 252-day percentile rank of 20d realized vol):
      - low_vol: < 25th percentile
      - high_vol: > 75th percentile
      - normal: 25th to 75th percentile
    """
    out = df.copy()

    out["ret_60d"] = out["Close"].pct_change(lookback)

    bull = (out["Close"] > out["ma_slow"]) & (out["ret_60d"] > 0)
    bear = (out["Close"] < out["ma_slow"]) & (out["ret_60d"] < 0)
    out["trend_regime"] = np.where(bull, "bull", np.where(bear, "bear", "neutral"))

    out["vol_pctile"] = out["volatility_20d"].rolling(252, min_periods=60).apply(
        lambda x: sp_stats.percentileofscore(x, x.iloc[-1]) / 100.0, raw=False
    )
    out["vol_regime"] = np.where(
        out["vol_pctile"] < 0.25, "low_vol",
        np.where(out["vol_pctile"] > 0.75, "high_vol", "normal"),
    )

    ma_dist = ((out["Close"] - out["ma_slow"]) / out["ma_slow"]).abs()
    trend_consistency = out["returns"].rolling(20).apply(
        lambda x: abs(np.mean(np.sign(x))), raw=True
    )
    out["regime_confidence"] = (ma_dist.clip(0, 0.1) / 0.1 * 0.5 + trend_consistency * 0.5).clip(0, 1)

    return out


# ------------------------------------------------------------------
# SIGNAL GENERATION
# ------------------------------------------------------------------

def generate_signals(
    df: pd.DataFrame,
    momentum_wt: float = 1.0,
    mean_rev_wt: float = 1.0,
    volume_wt: float = 1.0,
    quality_filter: bool = True,
    regime_aware: bool = True,
) -> pd.DataFrame:
    """
    Generate graded multi-factor scores and binary entry signals.

    Factors:
      - Momentum: Close > ma_fast and ma_fast > ma_slow (full weight if MACD_hist > 0)
      - Mean Reversion: RSI < 35 (graded by RSI < 25 and BB %B < 0.2)
      - Volume Breakout: vol_z > 1.5 (graded by vol_z > 2.5)
    """
    out = df.copy()

    strong_mom = (out["Close"] > out["ma_fast"]) & (out["ma_fast"] > out["ma_slow"]) & (out["MACD_hist"] > 0)
    weak_mom = (out["Close"] > out["ma_fast"]) & (out["ma_fast"] > out["ma_slow"])
    out["score_momentum"] = np.where(strong_mom, momentum_wt, np.where(weak_mom, momentum_wt * 0.5, 0.0))

    rsi_score = np.where(out["RSI"] < 25, 1.0, np.where(out["RSI"] < 35, 0.6, 0.0))
    bb_confirm = np.where(out["BB_pctB"] < 0.2, 1.0, 0.5)
    out["score_mean_rev"] = rsi_score * bb_confirm * mean_rev_wt

    vol_score = np.where(out["vol_z"] > 2.5, 1.0, np.where(out["vol_z"] > 1.5, 0.6, 0.0))
    out["score_volume"] = vol_score * volume_wt

    if quality_filter:
        quality_gate = np.where(out["rolling_sharpe"] > 0, 1.0, 0.5)
    else:
        quality_gate = 1.0

    if regime_aware and "trend_regime" in out.columns:
        regime_scale = np.where(
            out["trend_regime"] == "bull", 1.0,
            np.where(out["trend_regime"] == "neutral", 0.7, 0.3),
        )
        vol_scale = np.where(
            out["vol_regime"] == "low_vol", 1.2,
            np.where(out["vol_regime"] == "normal", 1.0, 0.6),
        )
    else:
        regime_scale = 1.0
        vol_scale = 1.0

    raw_score = out["score_momentum"] + out["score_mean_rev"] + out["score_volume"]
    out["composite_score"] = raw_score * quality_gate * regime_scale * vol_scale

    threshold = max(momentum_wt, mean_rev_wt, volume_wt)
    out["signal"] = np.where((threshold > 0) & (out["composite_score"] >= threshold), 1, 0)
    out["signal_strength"] = out["composite_score"]

    return out


# ------------------------------------------------------------------
# VECTORIZED MONTE CARLO
# ------------------------------------------------------------------

def monte_carlo_exit_vectorized(
    returns: np.ndarray,
    horizon: int = 5,
    n_sims: int = 500,
    exit_pct: float = 80,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> float:
    """Vectorized bootstrap Monte Carlo percentile of terminal wealth."""
    if len(returns) < 10:
        return 1.0
    generator = rng if rng is not None else np.random.default_rng(seed)
    sampled_indices = generator.integers(0, len(returns), size=(n_sims, horizon))
    sampled_returns = returns[sampled_indices]
    terminal_wealth = np.exp(sampled_returns.sum(axis=1))
    return float(np.percentile(terminal_wealth, exit_pct))


def monte_carlo_cone(
    returns: np.ndarray,
    last_price: float,
    horizon: int = 30,
    n_sims: int = 1000,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = 42,
) -> Dict[str, np.ndarray]:
    """Vectorized forward price projection cone using bootstrapped historical returns."""
    generator = rng if rng is not None else np.random.default_rng(seed)
    sampled_indices = generator.integers(0, len(returns), size=(n_sims, horizon))
    sampled_returns = returns[sampled_indices]
    cum_returns = np.cumsum(sampled_returns, axis=1)
    paths = last_price * np.exp(cum_returns)

    return {
        "p5": np.percentile(paths, 5, axis=0),
        "p10": np.percentile(paths, 10, axis=0),
        "p25": np.percentile(paths, 25, axis=0),
        "p50": np.percentile(paths, 50, axis=0),
        "p75": np.percentile(paths, 75, axis=0),
        "p90": np.percentile(paths, 90, axis=0),
        "p95": np.percentile(paths, 95, axis=0),
        "mean": np.mean(paths, axis=0),
        "paths": paths[:50],
    }


# ------------------------------------------------------------------
# POSITION SIZING & EXECUTION COST MODEL
# ------------------------------------------------------------------

def compute_position_size(
    capital: float,
    price: float,
    current_vol: float,
    target_vol: float = 0.15,
    max_position_pct: float = 1.0,
    signal_strength: float = 1.0,
) -> float:
    """
    Volatility-targeted share count scaled by signal strength and capped at max_position_pct.
    """
    if capital <= 0 or current_vol <= 0 or price <= 0 or signal_strength <= 0:
        return 0.0

    raw_pct = (target_vol / current_vol) * signal_strength
    capped_pct = min(raw_pct, max_position_pct)

    shares = (capital * capped_pct) / price
    return max(float(shares), 0.0)


def estimate_execution_cost(
    trade_value: float,
    adv: float,
    atr_pct: float,
    base_slippage_bps: float = 5,
    commission_bps: float = 10,
    price: Optional[float] = None,
) -> float:
    """
    Estimate total one-way transaction cost (commission + slippage + square-root impact).

    When `price` is provided, average daily traded value is computed accurately as
    `adv * price`; otherwise falls back to `adv * 100` for backward compatibility.
    """
    if trade_value <= 0:
        return 0.0

    commission = trade_value * commission_bps / 10000.0
    slippage = trade_value * base_slippage_bps / 10000.0

    if adv > 0 and atr_pct > 0:
        ref_price = price if (price is not None and price > 0) else 100.0
        adv_value = adv * ref_price
        participation_rate = trade_value / adv_value if adv_value > 0 else 0.0
        impact_bps = atr_pct * 100.0 * np.sqrt(min(participation_rate, 0.1))
        impact = trade_value * impact_bps / 10000.0
    else:
        impact = 0.0

    return float(commission + slippage + impact)


# ------------------------------------------------------------------
# BACKTESTING ENGINE
# ------------------------------------------------------------------

@dataclass
class BacktestConfig:
    """Configuration parameters for single-asset event-driven backtesting."""
    initial_capital: float = 100000.0
    target_vol: float = 0.15
    max_position_pct: float = 1.0
    exit_mc_threshold: float = 1.005
    rsi_exit: float = 70
    base_slippage_bps: float = 5
    commission_bps: float = 10
    use_vol_sizing: bool = True
    mc_exit_horizon: int = 5
    mc_exit_sims: int = 500
    lookback: int = 60
    random_seed: Optional[int] = 42


def run_backtest(df: pd.DataFrame, config: BacktestConfig) -> dict:
    """
    Run single-asset event-driven backtest with vol-targeted sizing,
    realistic execution costs, and regime-adjusted Monte Carlo / RSI exits.
    """
    capital = float(config.initial_capital)
    position = 0.0
    entry_price = 0.0
    entry_date = None
    equity_curve = []
    trades = []
    signals_log = []
    daily_positions = []
    total_costs = 0.0

    rng = np.random.default_rng(config.random_seed)

    returns_arr = df["returns"].values
    close_arr = df["Close"].values
    rsi_arr = df["RSI"].values
    signal_arr = df["signal"].values
    vol_arr = df["volatility_20d"].values
    atr_pct_arr = df["ATR_pct"].values
    adv_arr = df["adv_20d"].values
    signal_strength_arr = (
        df["signal_strength"].values if "signal_strength" in df.columns else signal_arr.astype(float)
    )
    dates = df.index

    if "trend_regime" in df.columns:
        regime_arr = df["trend_regime"].values
    else:
        regime_arr = np.full(len(df), "neutral")

    lookback = config.lookback

    for i in range(lookback, len(df)):
        sig = signal_arr[i]
        price = float(close_arr[i])
        rsi_val = float(rsi_arr[i])
        current_vol = float(vol_arr[i])
        regime = str(regime_arr[i])

        if regime == "bear":
            exit_threshold = config.exit_mc_threshold * 1.01
            rsi_exit = config.rsi_exit - 5
        elif regime == "bull":
            exit_threshold = config.exit_mc_threshold * 0.99
            rsi_exit = config.rsi_exit + 5
        else:
            exit_threshold = config.exit_mc_threshold
            rsi_exit = config.rsi_exit

        # Entry
        if sig == 1 and position == 0 and capital > 0 and price > 0:
            if config.use_vol_sizing:
                position = compute_position_size(
                    capital,
                    price,
                    current_vol,
                    config.target_vol,
                    config.max_position_pct,
                    signal_strength=min(float(signal_strength_arr[i]) / 2.0, 1.0),
                )
            else:
                position = capital / price

            if position > 0:
                trade_value = position * price
                cost = estimate_execution_cost(
                    trade_value,
                    float(adv_arr[i]),
                    float(atr_pct_arr[i]),
                    config.base_slippage_bps,
                    config.commission_bps,
                    price=price,
                )

                # Prevent cash from going negative when sizing reaches ~100% of capital
                if trade_value + cost > capital:
                    scale = capital / (trade_value + cost)
                    position *= scale
                    trade_value = position * price
                    cost = estimate_execution_cost(
                        trade_value,
                        float(adv_arr[i]),
                        float(atr_pct_arr[i]),
                        config.base_slippage_bps,
                        config.commission_bps,
                        price=price,
                    )
                    if trade_value + cost > capital:
                        cost = max(0.0, capital - trade_value)

                capital -= (trade_value + cost)
                total_costs += cost
                entry_price = price
                entry_date = dates[i]

                trades.append({
                    "date": dates[i],
                    "type": "BUY",
                    "price": price,
                    "shares": round(position, 2),
                    "cost": round(cost, 2),
                    "regime": regime,
                })
                signals_log.append({"date": dates[i], "action": "BUY", "price": price})

        # Exit
        elif position > 0:
            hist_returns = returns_arr[max(0, i - lookback):i]
            expected_move = monte_carlo_exit_vectorized(
                hist_returns,
                config.mc_exit_horizon,
                config.mc_exit_sims,
                rng=rng,
            )

            if expected_move < exit_threshold or rsi_val > rsi_exit:
                trade_value = position * price
                cost = estimate_execution_cost(
                    trade_value,
                    float(adv_arr[i]),
                    float(atr_pct_arr[i]),
                    config.base_slippage_bps,
                    config.commission_bps,
                    price=price,
                )
                capital += (trade_value - cost)
                total_costs += cost

                pnl_pct = (price / entry_price - 1) * 100
                hold_days = (dates[i] - entry_date).days if entry_date else 0

                trades.append({
                    "date": dates[i],
                    "type": "SELL",
                    "price": price,
                    "shares": round(position, 2),
                    "cost": round(cost, 2),
                    "pnl_pct": round(pnl_pct, 2),
                    "hold_days": hold_days,
                    "regime": regime,
                })
                signals_log.append({"date": dates[i], "action": "SELL", "price": price})
                position = 0.0
                entry_price = 0.0
                entry_date = None

        equity = (position * price + capital) if position > 0 else capital
        equity_curve.append(equity)
        daily_positions.append(position * price if position > 0 else 0.0)

    equity_series = pd.Series(equity_curve, index=dates[lookback:], name="Equity")

    position_series = pd.Series(daily_positions, index=dates[lookback:])
    daily_turnover = position_series.diff().abs()
    avg_turnover = float(daily_turnover.mean() / config.initial_capital) if config.initial_capital > 0 else 0.0

    return {
        "equity": equity_series,
        "trades": trades,
        "signals": signals_log,
        "final_capital": equity_curve[-1] if equity_curve else config.initial_capital,
        "total_costs": total_costs,
        "avg_daily_turnover": avg_turnover,
    }


# ------------------------------------------------------------------
# WALK-FORWARD VALIDATION
# ------------------------------------------------------------------

def run_walk_forward(
    df: pd.DataFrame,
    config: BacktestConfig,
    n_folds: int = 5,
    train_pct: float = 0.7,
    params_to_test: Optional[dict] = None,
) -> dict:
    """Split data into rolling folds and evaluate out-of-sample test slices."""
    n = len(df)
    fold_size = n // n_folds
    results = []
    oos_equities = []

    for fold in range(n_folds):
        start_idx = fold * fold_size
        end_idx = min(start_idx + fold_size + config.lookback, n)

        if end_idx - start_idx < config.lookback + 60:
            continue

        fold_data = df.iloc[start_idx:end_idx].copy()
        split_idx = int(len(fold_data) * train_pct)

        train_data = fold_data.iloc[:split_idx]
        test_data = fold_data.iloc[split_idx:]

        if len(test_data) < config.lookback + 20:
            continue

        bt = run_backtest(test_data, config)

        if len(bt["equity"]) < 5:
            continue

        returns = bt["equity"].pct_change().dropna()
        if len(returns) < 5:
            continue

        sharpe = np.sqrt(252) * returns.mean() / returns.std() if returns.std() > 0 else 0.0
        total_ret = bt["equity"].iloc[-1] / bt["equity"].iloc[0] - 1.0

        dd = bt["equity"] / bt["equity"].cummax() - 1.0
        max_dd = dd.min()

        results.append({
            "fold": fold + 1,
            "train_start": train_data.index[0].strftime("%Y-%m-%d"),
            "train_end": train_data.index[-1].strftime("%Y-%m-%d"),
            "test_start": test_data.index[config.lookback if config.lookback < len(test_data) else 0].strftime("%Y-%m-%d"),
            "test_end": test_data.index[-1].strftime("%Y-%m-%d"),
            "oos_return": round(float(total_ret * 100), 2),
            "oos_sharpe": round(float(sharpe), 2),
            "oos_max_dd": round(float(max_dd * 100), 2),
            "n_trades": len([t for t in bt["trades"] if t["type"] == "SELL"]),
        })

        oos_equities.append(bt["equity"])

    if results:
        avg_sharpe = float(np.mean([r["oos_sharpe"] for r in results]))
        avg_return = float(np.mean([r["oos_return"] for r in results]))
        avg_dd = float(np.mean([r["oos_max_dd"] for r in results]))
        sharpe_std = float(np.std([r["oos_sharpe"] for r in results]))
        consistency = sum(1 for r in results if r["oos_sharpe"] > 0) / len(results)
    else:
        avg_sharpe = avg_return = avg_dd = sharpe_std = consistency = 0.0

    return {
        "folds": results,
        "oos_equities": oos_equities,
        "avg_oos_sharpe": round(avg_sharpe, 2),
        "avg_oos_return": round(avg_return, 2),
        "avg_oos_max_dd": round(avg_dd, 2),
        "sharpe_stability": round(sharpe_std, 2),
        "consistency": round(consistency * 100, 1),
    }


# ------------------------------------------------------------------
# STATISTICAL SIGNIFICANCE TESTING
# ------------------------------------------------------------------

def bootstrap_sharpe_ci(
    returns: pd.Series,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: Optional[int] = 42,
) -> dict:
    """Bootstrap confidence interval and p-value for annualized Sharpe ratio."""
    returns_arr = returns.values
    n = len(returns_arr)
    rng = np.random.default_rng(seed)

    # Sample all bootstrap draws in one vectorized pass
    indices = rng.integers(0, n, size=(n_bootstrap, n))
    samples = returns_arr[indices]
    mus = samples.mean(axis=1)
    sigmas = samples.std(axis=1)
    sharpe_samples = np.where(sigmas > 0, np.sqrt(252) * mus / sigmas, 0.0)

    alpha = (1 - confidence) / 2
    ci_low = float(np.percentile(sharpe_samples, alpha * 100))
    ci_high = float(np.percentile(sharpe_samples, (1 - alpha) * 100))
    p_value = float(np.mean(sharpe_samples <= 0))

    return {
        "sharpe_mean": round(float(np.mean(sharpe_samples)), 3),
        "sharpe_median": round(float(np.median(sharpe_samples)), 3),
        "ci_low": round(ci_low, 3),
        "ci_high": round(ci_high, 3),
        "p_value": round(p_value, 4),
        "is_significant": bool(p_value < 0.05),
        "distribution": sharpe_samples,
    }


def permutation_test_alpha(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    n_perms: int = 2000,
    seed: Optional[int] = 42,
) -> dict:
    """Sign-flip permutation test for annualized excess return over benchmark."""
    aligned = pd.concat([strategy_returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 30:
        return {"p_value": 1.0, "is_significant": False, "observed_alpha": 0.0}

    aligned.columns = ["strategy", "benchmark"]
    excess = (aligned["strategy"] - aligned["benchmark"]).values
    observed_excess = float(excess.mean() * 252)

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1, 1], size=(n_perms, len(excess)))
    null_alphas = (signs * excess).mean(axis=1) * 252

    p_value = float(np.mean(np.abs(null_alphas) >= abs(observed_excess)))

    return {
        "observed_alpha": round(observed_excess * 100, 3),
        "p_value": round(p_value, 4),
        "is_significant": bool(p_value < 0.05),
        "null_distribution": null_alphas,
    }


# ------------------------------------------------------------------
# CROSS-SECTIONAL PORTFOLIO CONSTRUCTION
# ------------------------------------------------------------------

def rank_universe_cross_sectional(
    universe_data: Dict[str, pd.DataFrame],
    top_n: int = 5,
    ma_fast: int = 20,
    ma_slow: int = 50,
    weights: tuple = (1.0, 1.0, 1.0),
    quality_filter: bool = True,
    regime_aware: bool = True,
) -> pd.DataFrame:
    """Rank all stocks in the universe by latest multi-factor signal strength."""
    rankings = []

    for ticker, raw_df in universe_data.items():
        try:
            feat_df = compute_features(raw_df, ma_fast, ma_slow)
            if len(feat_df) < 60:
                continue
            feat_df = detect_regime(feat_df)
            sig_df = generate_signals(
                feat_df,
                weights[0],
                weights[1],
                weights[2],
                quality_filter=quality_filter,
                regime_aware=regime_aware,
            )

            latest = sig_df.iloc[-1]
            recent_5d = sig_df.tail(5)

            rankings.append({
                "ticker": ticker,
                "name": STOCK_UNIVERSE.get(ticker, ticker),
                "price": round(float(latest["Close"]), 2),
                "signal_strength": round(float(latest["signal_strength"]), 3),
                "signal": int(latest["signal"]),
                "RSI": round(float(latest["RSI"]), 1),
                "volatility": round(float(latest["volatility_20d"]) * 100, 1),
                "regime": str(latest["trend_regime"]),
                "vol_regime": str(latest["vol_regime"]),
                "ma_spread": round(float(latest["ma_spread"]), 2),
                "rolling_sharpe": round(float(latest["rolling_sharpe"]), 2),
                "5d_avg_signal": round(float(recent_5d["signal_strength"].mean()), 3),
                "return_20d": round(float(raw_df["Close"].pct_change(20).iloc[-1]) * 100, 2),
            })
        except Exception:
            continue

    if not rankings:
        return pd.DataFrame()

    rank_df = pd.DataFrame(rankings)
    rank_df = rank_df.sort_values("signal_strength", ascending=False).reset_index(drop=True)
    rank_df["rank"] = range(1, len(rank_df) + 1)
    return rank_df


def construct_portfolio_weights(
    rank_df: pd.DataFrame,
    universe_data: Dict[str, pd.DataFrame],
    method: str = "inverse_vol",
    top_n: int = 5,
) -> Dict[str, float]:
    """Compute portfolio weights for the top-N ranked stocks."""
    if rank_df.empty or top_n <= 0:
        return {}

    top = rank_df.head(top_n)
    tickers = top["ticker"].tolist()
    if not tickers:
        return {}

    if method == "equal_weight":
        w = {t: 1.0 / len(tickers) for t in tickers}

    elif method == "inverse_vol":
        vols = {}
        for t in tickers:
            if t in universe_data:
                ret = universe_data[t]["Close"].pct_change().dropna()
                vol = float(ret.tail(60).std() * np.sqrt(252))
                if vol > 0:
                    vols[t] = vol
        if not vols:
            return {t: 1.0 / len(tickers) for t in tickers}
        inv_vols = {t: 1.0 / v for t, v in vols.items()}
        total = sum(inv_vols.values())
        w = {t: v / total for t, v in inv_vols.items()}

    elif method == "signal_weighted":
        strengths = dict(zip(top["ticker"], top["signal_strength"]))
        total = sum(strengths.values())
        if total > 0:
            w = {t: s / total for t, s in strengths.items()}
        else:
            w = {t: 1.0 / len(tickers) for t in tickers}
    else:
        w = {t: 1.0 / len(tickers) for t in tickers}

    return w


# ------------------------------------------------------------------
# PERFORMANCE ANALYTICS
# ------------------------------------------------------------------

def compute_metrics(
    equity: pd.Series,
    initial_capital: float = 100000.0,
    benchmark_returns: Optional[pd.Series] = None,
) -> dict:
    """Compute return, risk, drawdown, and benchmark-relative analytics."""
    returns = equity.pct_change().dropna()
    if len(returns) < 2:
        return {}

    total_ret = equity.iloc[-1] / equity.iloc[0] - 1.0
    n_years = len(returns) / 252.0
    cagr = (1.0 + total_ret) ** (1.0 / max(n_years, 0.01)) - 1.0

    sharpe = np.sqrt(252) * returns.mean() / returns.std() if returns.std() > 0 else 0.0

    downside = returns[returns < 0]
    sortino_denom = downside.std() if len(downside) > 0 else returns.std()
    sortino = np.sqrt(252) * returns.mean() / sortino_denom if sortino_denom > 0 else 0.0

    drawdown = equity / equity.cummax() - 1.0
    max_dd = drawdown.min()

    calmar = cagr / abs(max_dd) if abs(max_dd) > 0 else 0.0
    win_rate = (returns > 0).sum() / len(returns) * 100.0

    gross_profit = returns[returns > 0].sum()
    gross_loss = abs(returns[returns < 0].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    p95 = np.percentile(returns, 95)
    p5 = abs(np.percentile(returns, 5))
    tail_ratio = p95 / p5 if p5 > 0 else float("inf")

    ann_vol = returns.std() * np.sqrt(252)

    metrics = {
        "Total Return (%)": round(float(total_ret * 100), 2),
        "CAGR (%)": round(float(cagr * 100), 2),
        "Ann. Volatility (%)": round(float(ann_vol * 100), 2),
        "Sharpe Ratio": round(float(sharpe), 2),
        "Sortino Ratio": round(float(sortino), 2),
        "Max Drawdown (%)": round(float(max_dd * 100), 2),
        "Calmar Ratio": round(float(calmar), 2),
        "Daily Win Rate (%)": round(float(win_rate), 1),
        "Profit Factor": round(float(profit_factor), 2),
        "Tail Ratio": round(float(tail_ratio), 2),
    }

    if benchmark_returns is not None:
        aligned = pd.concat([returns, benchmark_returns], axis=1, join="inner").dropna()
        if len(aligned) > 10:
            aligned.columns = ["strategy", "benchmark"]
            cov = np.cov(aligned["strategy"], aligned["benchmark"])
            beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
            alpha = (aligned["strategy"].mean() - beta * aligned["benchmark"].mean()) * 252

            active_returns = aligned["strategy"] - aligned["benchmark"]
            tracking_error = active_returns.std() * np.sqrt(252)
            info_ratio = (active_returns.mean() * 252) / tracking_error if tracking_error > 0 else 0.0

            metrics["Beta"] = round(float(beta), 2)
            metrics["Alpha (ann.)"] = round(float(alpha * 100), 2)
            metrics["Information Ratio"] = round(float(info_ratio), 2)
            metrics["Tracking Error (%)"] = round(float(tracking_error * 100), 2)

    return metrics


# ------------------------------------------------------------------
# INFORMATION COEFFICIENT (IC) ANALYSIS
# ------------------------------------------------------------------

def compute_rolling_ic(
    universe_data: Dict[str, pd.DataFrame],
    ma_fast: int = 20,
    ma_slow: int = 50,
    weights: tuple = (1.0, 1.0, 1.0),
    forward_days: Optional[List[int]] = None,
    rolling_window: int = 60,
    quality_filter: bool = True,
    regime_aware: bool = True,
) -> dict:
    """Compute rolling cross-sectional Spearman rank Information Coefficient."""
    if forward_days is None:
        forward_days = [5, 10, 20]

    processed = {}
    for ticker, raw_df in universe_data.items():
        try:
            feat = compute_features(raw_df, ma_fast, ma_slow)
            if len(feat) < 100:
                continue
            feat = detect_regime(feat)
            sig = generate_signals(
                feat,
                weights[0],
                weights[1],
                weights[2],
                quality_filter=quality_filter,
                regime_aware=regime_aware,
            )
            processed[ticker] = sig
        except Exception:
            continue

    if len(processed) < 5:
        return {"error": "Not enough stocks with valid data"}

    all_indices = [df.index for df in processed.values()]
    common_start = max(idx.min() for idx in all_indices)
    common_end = min(idx.max() for idx in all_indices)

    ref_dates = processed[list(processed.keys())[0]].loc[common_start:common_end].index

    results = {}
    for fwd in forward_days:
        ic_series = []
        ic_dates = []

        for i in range(rolling_window, len(ref_dates) - fwd):
            date = ref_dates[i]

            signals = []
            fwd_returns = []

            for df in processed.values():
                if date in df.index:
                    loc = df.index.get_loc(date)
                    if loc + fwd < len(df):
                        sig_val = df.iloc[loc]["signal_strength"]
                        fwd_ret = np.log(df.iloc[loc + fwd]["Close"] / df.iloc[loc]["Close"])
                        signals.append(sig_val)
                        fwd_returns.append(fwd_ret)

            if len(signals) >= 5:
                corr, _ = sp_stats.spearmanr(signals, fwd_returns)
                if not np.isnan(corr):
                    ic_series.append(corr)
                    ic_dates.append(date)

        if ic_series:
            ic_arr = np.array(ic_series)
            avg_ic = float(np.mean(ic_arr))
            ic_std = float(np.std(ic_arr))
            t_stat = avg_ic / (ic_std / np.sqrt(len(ic_arr))) if ic_std > 0 else 0.0
            hit_rate = float(np.mean(ic_arr > 0) * 100)

            results[f"{fwd}d"] = {
                "ic_series": pd.Series(ic_arr, index=ic_dates),
                "avg_ic": round(avg_ic, 4),
                "ic_std": round(ic_std, 4),
                "t_stat": round(float(t_stat), 2),
                "hit_rate": round(hit_rate, 1),
                "is_significant": bool(abs(t_stat) > 2.0),
                "n_observations": len(ic_arr),
            }

    return results


# ------------------------------------------------------------------
# FACTOR CORRELATION DIAGNOSTICS
# ------------------------------------------------------------------

def compute_factor_correlations(df: pd.DataFrame) -> dict:
    """Compute static Spearman and rolling 60-day factor score correlations."""
    factor_cols = ["score_momentum", "score_mean_rev", "score_volume"]
    factors = df[factor_cols].copy()
    factors.columns = ["Momentum", "Mean Rev.", "Volume"]

    static_corr = factors.corr(method="spearman")

    rolling_corrs = {}
    pairs = [("Momentum", "Mean Rev."), ("Momentum", "Volume"), ("Mean Rev.", "Volume")]
    for a, b in pairs:
        rolling_corrs[f"{a} x {b}"] = factors[a].rolling(60, min_periods=30).corr(factors[b])

    return {
        "static": static_corr,
        "rolling": rolling_corrs,
        "factor_data": factors,
    }


# ------------------------------------------------------------------
# COST SENSITIVITY ANALYSIS
# ------------------------------------------------------------------

def cost_sensitivity_analysis(
    df: pd.DataFrame,
    base_config: BacktestConfig,
    cost_range_bps: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Sweep round-trip transaction costs and evaluate strategy robustness."""
    if cost_range_bps is None:
        cost_range_bps = [0, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100]

    results = []
    for total_cost in cost_range_bps:
        config = BacktestConfig(
            initial_capital=base_config.initial_capital,
            target_vol=base_config.target_vol,
            max_position_pct=base_config.max_position_pct,
            exit_mc_threshold=base_config.exit_mc_threshold,
            rsi_exit=base_config.rsi_exit,
            base_slippage_bps=total_cost // 2,
            commission_bps=total_cost - total_cost // 2,
            use_vol_sizing=base_config.use_vol_sizing,
            mc_exit_horizon=base_config.mc_exit_horizon,
            mc_exit_sims=base_config.mc_exit_sims,
            lookback=base_config.lookback,
            random_seed=base_config.random_seed,
        )

        bt = run_backtest(df, config)
        equity = bt["equity"]
        returns = equity.pct_change().dropna()

        if len(returns) < 10:
            continue

        sharpe = np.sqrt(252) * returns.mean() / returns.std() if returns.std() > 0 else 0.0
        total_ret = (equity.iloc[-1] / equity.iloc[0] - 1.0) * 100.0
        dd = (equity / equity.cummax() - 1.0).min() * 100.0
        n_trades = len([t for t in bt["trades"] if t["type"] == "SELL"])

        results.append({
            "cost_bps": total_cost,
            "sharpe": round(float(sharpe), 3),
            "total_return_pct": round(float(total_ret), 2),
            "max_dd_pct": round(float(dd), 2),
            "n_trades": n_trades,
            "total_costs": round(float(bt["total_costs"]), 0),
        })

    return pd.DataFrame(results)


def find_breakeven_cost(sensitivity_df: pd.DataFrame) -> float:
    """Linearly interpolate the cost (bps) where Sharpe ratio crosses zero."""
    if sensitivity_df.empty:
        return 0.0

    df = sensitivity_df.sort_values("cost_bps")
    for i in range(len(df) - 1):
        s1 = df.iloc[i]["sharpe"]
        s2 = df.iloc[i + 1]["sharpe"]
        c1 = df.iloc[i]["cost_bps"]
        c2 = df.iloc[i + 1]["cost_bps"]
        if s1 >= 0 and s2 < 0:
            breakeven = c1 + (0 - s1) * (c2 - c1) / (s2 - s1)
            return round(float(breakeven), 1)

    if df["sharpe"].iloc[-1] > 0:
        return float("inf")
    return 0.0


# ------------------------------------------------------------------
# CROSS-SECTIONAL LONG-SHORT BACKTEST
# ------------------------------------------------------------------

def run_long_short_backtest(
    universe_data: Dict[str, pd.DataFrame],
    ma_fast: int = 20,
    ma_slow: int = 50,
    weights: tuple = (1.0, 1.0, 1.0),
    top_n: int = 5,
    bottom_n: int = 5,
    rebalance_freq: int = 20,
    initial_capital: float = 100000.0,
    quality_filter: bool = True,
    regime_aware: bool = True,
) -> dict:
    """Dollar-neutral cross-sectional long-short portfolio backtest."""
    processed = {}
    for ticker, raw_df in universe_data.items():
        try:
            feat = compute_features(raw_df, ma_fast, ma_slow)
            if len(feat) < 100:
                continue
            feat = detect_regime(feat)
            sig = generate_signals(
                feat,
                weights[0],
                weights[1],
                weights[2],
                quality_filter=quality_filter,
                regime_aware=regime_aware,
            )
            processed[ticker] = sig
        except Exception:
            continue

    if len(processed) < top_n + bottom_n:
        return {"error": "Not enough stocks"}

    all_indices = [df.index for df in processed.values()]
    common_start = max(idx.min() for idx in all_indices)
    common_end = min(idx.max() for idx in all_indices)

    ref_ticker = list(processed.keys())[0]
    ref_dates = processed[ref_ticker].loc[common_start:common_end].index

    if len(ref_dates) < rebalance_freq + 10:
        return {"error": "Not enough common dates"}

    ls_returns = []
    long_returns = []
    short_returns = []
    ls_dates = []
    rebalance_log = []

    for i in range(0, len(ref_dates) - rebalance_freq, rebalance_freq):
        rebal_date = ref_dates[i]

        scores = {}
        for ticker, df in processed.items():
            if rebal_date in df.index:
                scores[ticker] = float(df.loc[rebal_date, "signal_strength"])

        if len(scores) < top_n + bottom_n:
            continue

        sorted_tickers = sorted(scores, key=scores.get, reverse=True)
        longs = sorted_tickers[:top_n]
        shorts = sorted_tickers[-bottom_n:]

        rebalance_log.append({
            "date": rebal_date.strftime("%Y-%m-%d"),
            "longs": [t.replace(".NS", "") for t in longs],
            "shorts": [t.replace(".NS", "") for t in shorts],
            "long_avg_score": round(float(np.mean([scores[t] for t in longs])), 3),
            "short_avg_score": round(float(np.mean([scores[t] for t in shorts])), 3),
        })

        for j in range(i, min(i + rebalance_freq, len(ref_dates) - 1)):
            date_today = ref_dates[j]
            date_tomorrow = ref_dates[j + 1]

            long_ret = []
            short_ret = []

            for t in longs:
                df = processed[t]
                if date_today in df.index and date_tomorrow in df.index:
                    r = np.log(df.loc[date_tomorrow, "Close"] / df.loc[date_today, "Close"])
                    long_ret.append(r)

            for t in shorts:
                df = processed[t]
                if date_today in df.index and date_tomorrow in df.index:
                    r = np.log(df.loc[date_tomorrow, "Close"] / df.loc[date_today, "Close"])
                    short_ret.append(r)

            if long_ret and short_ret:
                avg_long = float(np.mean(long_ret))
                avg_short = float(np.mean(short_ret))
                ls_ret = avg_long - avg_short

                ls_returns.append(ls_ret)
                long_returns.append(avg_long)
                short_returns.append(avg_short)
                ls_dates.append(date_tomorrow)

    if not ls_returns:
        return {"error": "No valid trading periods"}

    ls_series = pd.Series(ls_returns, index=ls_dates, name="L/S Returns")
    long_series = pd.Series(long_returns, index=ls_dates, name="Long Returns")
    short_series = pd.Series(short_returns, index=ls_dates, name="Short Returns")

    ls_equity = initial_capital * np.exp(np.cumsum(ls_returns))
    long_equity = initial_capital * np.exp(np.cumsum(long_returns))

    ls_equity_s = pd.Series(ls_equity, index=ls_dates)
    long_equity_s = pd.Series(long_equity, index=ls_dates)

    sharpe = np.sqrt(252) * ls_series.mean() / ls_series.std() if ls_series.std() > 0 else 0.0
    total_ret = (ls_equity[-1] / initial_capital - 1.0) * 100.0
    dd = pd.Series(ls_equity, index=ls_dates)
    max_dd = (dd / dd.cummax() - 1.0).min() * 100.0

    n_years = len(ls_returns) / 252.0
    cagr = ((ls_equity[-1] / initial_capital) ** (1.0 / max(n_years, 0.01)) - 1.0) * 100.0

    return {
        "ls_equity": ls_equity_s,
        "long_equity": long_equity_s,
        "ls_returns": ls_series,
        "long_returns": long_series,
        "short_returns": short_series,
        "rebalance_log": rebalance_log,
        "sharpe": round(float(sharpe), 2),
        "total_return": round(float(total_ret), 2),
        "cagr": round(float(cagr), 2),
        "max_dd": round(float(max_dd), 2),
        "n_rebalances": len(rebalance_log),
        "avg_daily_ls_return": round(float(ls_series.mean() * 10000), 2),
    }
