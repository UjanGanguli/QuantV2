# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""
Core quantitative strategy engine for NSE equities.

Provides pure-Python/NumPy/Pandas/SciPy functions for feature engineering,
regime detection, multi-factor signal scoring, volatility-targeted sizing,
execution cost modeling, event-driven and cross-sectional backtesting,
walk-forward validation, and statistical significance testing.
"""

from dataclasses import dataclass, replace
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.optimize import minimize

from quantv2.core.liquidity_capacity import (
    apply_participation_cap,
    compute_rolling_median_traded_value,
    estimate_days_to_trade,
)
from quantv2.core.log_safety import get_safe_logger, safe_log_value
from quantv2.core.workload_limits import validate_series_rows, validate_ticker_count
from quantv2.data.trading_calendar import (
    NSE_CALENDAR,
    ExchangeCalendar,
    audit_price_dates,
    count_trading_sessions,
    resolve_rebalance_date,
    sessions_per_year_for_range,
)

logger = get_safe_logger(__name__)


# ------------------------------------------------------------------
# STOCK UNIVERSE
# ------------------------------------------------------------------

BENCHMARK_TICKER = "^NSEI"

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
    "TMPV.NS": "Tata Motors Passenger Vehicles",
    "TATASTEEL.NS": "Tata Steel",
    "AXISBANK.NS": "Axis Bank",
    "BAJFINANCE.NS": "Bajaj Finance",
    "SUNPHARMA.NS": "Sun Pharma",
    "TITAN.NS": "Titan Company",
    "ADANIENT.NS": "Adani Enterprises",
}


STOCK_SECTORS: Dict[str, str] = {
    "RELIANCE.NS": "Energy",
    "TCS.NS": "IT",
    "INFY.NS": "IT",
    "HDFCBANK.NS": "Financials",
    "ICICIBANK.NS": "Financials",
    "BHARTIARTL.NS": "Telecom",
    "SBIN.NS": "Financials",
    "ITC.NS": "FMCG",
    "LT.NS": "Industrials",
    "WIPRO.NS": "IT",
    "HINDUNILVR.NS": "FMCG",
    "KOTAKBANK.NS": "Financials",
    "MARUTI.NS": "Autos",
    "TMPV.NS": "Autos",
    "TATASTEEL.NS": "Metals",
    "AXISBANK.NS": "Financials",
    "BAJFINANCE.NS": "Financials",
    "SUNPHARMA.NS": "Pharma",
    "TITAN.NS": "Consumer",
    "ADANIENT.NS": "Industrials",
}

UNIVERSE_PRESETS: Dict[str, List[str]] = {
    "All 20 NSE Large-Cap": list(STOCK_UNIVERSE.keys()),
    "Nifty Financials": [k for k, v in STOCK_SECTORS.items() if v == "Financials"],
    "Nifty IT & Telecom": [k for k, v in STOCK_SECTORS.items() if v in {"IT", "Telecom"}],
    "Autos, Metals & Industrials": [
        k for k, v in STOCK_SECTORS.items() if v in {"Autos", "Metals", "Industrials"}
    ],
    "Consumer, FMCG, Pharma & Energy": [
        k for k, v in STOCK_SECTORS.items() if v in {"Consumer", "FMCG", "Pharma", "Energy"}
    ],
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
    use_wilder_rsi: bool = True,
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

    # RSI (Wilder exponential smoothing by default, or simple rolling mean)
    delta = out["Close"].diff()
    up = delta.where(delta > 0, 0.0)
    down = -delta.where(delta < 0, 0.0)
    if use_wilder_rsi:
        gain = up.ewm(alpha=1.0 / rsi_window, min_periods=rsi_window, adjust=False).mean()
        loss = down.ewm(alpha=1.0 / rsi_window, min_periods=rsi_window, adjust=False).mean()
    else:
        gain = up.rolling(rsi_window).mean()
        loss = down.rolling(rsi_window).mean()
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

    out = out.dropna()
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
        lambda x: float(np.mean(x <= x[-1])), raw=True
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
    integer_shares: bool = False,
) -> float:
    """
    Volatility-targeted share count scaled by signal strength and capped at max_position_pct.
    """
    if capital <= 0 or current_vol <= 0 or price <= 0 or signal_strength <= 0:
        return 0.0

    raw_pct = (target_vol / current_vol) * signal_strength
    capped_pct = min(raw_pct, max_position_pct)

    shares = (capital * capped_pct) / price
    if integer_shares:
        shares = np.floor(shares)
    return max(float(shares), 0.0)


def estimate_execution_cost(
    trade_value: float,
    adv: float,
    atr_pct: float,
    base_slippage_bps: float = 5,
    commission_bps: float = 10,
    price: Optional[float] = None,
    include_nse_charges: bool = False,
    side: str = "BUY",
) -> float:
    """
    Estimate total one-way transaction cost.

    Components:
    - Brokerage commission (bps)
    - Base bid-ask slippage (bps)
    - Square-root market impact using `adv * price` (falls back to `adv * 100`)
    - Optional NSE equity delivery statutory charges (STT, exchange/SEBI fees,
      stamp duty on BUY, and 18% GST on brokerage + exchange charges)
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

    statutory = 0.0
    if include_nse_charges:
        stt = trade_value * 0.001  # 0.1% NSE delivery STT on both sides
        exch_sebi = trade_value * 0.0000325  # ~0.325 bps NSE + SEBI turnover
        stamp_duty = trade_value * 0.00015 if side.upper() == "BUY" else 0.0
        gst = 0.18 * (commission + exch_sebi)
        statutory = stt + exch_sebi + stamp_duty + gst

    return float(commission + slippage + impact + statutory)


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
    execution_timing: str = "next_open"  # "next_open", "next_close", or "same_close"
    include_nse_charges: bool = False
    atr_stop_mult: Optional[float] = 2.5
    trailing_stop_pct: Optional[float] = None
    max_hold_days: Optional[int] = None
    min_hold_days: int = 0
    integer_shares: bool = False
    check_intraday_stops: bool = True
    calendar: Optional[ExchangeCalendar] = None
    max_participation_rate: Optional[float] = None
    liquidity_lookback: int = 20


def run_backtest(df: pd.DataFrame, config: BacktestConfig) -> dict:
    """
    Run single-asset event-driven backtest with vol-targeted sizing,
    realistic execution costs, stop-loss controls, and next-bar execution.
    """
    validate_series_rows(df)
    capital = float(config.initial_capital)
    position = 0.0
    entry_price = 0.0
    entry_atr = 0.0
    peak_price = 0.0
    entry_date = None
    entry_bar_idx = -1
    equity_curve = []
    trades = []
    signals_log = []
    daily_positions = []
    total_costs = 0.0

    rng = np.random.default_rng(config.random_seed)

    returns_arr = df["returns"].values
    close_arr = df["Close"].values
    open_arr = df["Open"].values if "Open" in df.columns else close_arr
    high_arr = df["High"].values if "High" in df.columns else close_arr
    low_arr = df["Low"].values if "Low" in df.columns else close_arr
    rsi_arr = df["RSI"].values
    signal_arr = df["signal"].values
    vol_arr = df["volatility_20d"].values
    atr_arr = df["ATR"].values if "ATR" in df.columns else (df["ATR_pct"].values / 100.0 * close_arr)
    atr_pct_arr = df["ATR_pct"].values
    adv_arr = df["adv_20d"].values
    median_tv_series = compute_rolling_median_traded_value(df, window=config.liquidity_lookback)
    median_tv_arr = median_tv_series.values if len(median_tv_series) == len(df) else np.zeros(len(df))
    clipped_trade_count = 0
    liquidity_records: List[dict] = []
    liquidity_blocked_reason = ""
    signal_strength_arr = (
        df["signal_strength"].values if "signal_strength" in df.columns else signal_arr.astype(float)
    )
    dates = df.index

    if "trend_regime" in df.columns:
        regime_arr = df["trend_regime"].values
    else:
        regime_arr = np.full(len(df), "neutral")

    lookback = config.lookback
    timing = config.execution_timing
    pending_action: Optional[str] = None
    pending_reason: str = ""
    pending_signal_strength: float = 1.0

    def _execute_buy(bar_idx: int, fill_price: float, bar_vol: float, sig_strength: float, regime: str) -> None:
        nonlocal capital, position, entry_price, entry_atr, peak_price, entry_date, entry_bar_idx, total_costs
        nonlocal clipped_trade_count, liquidity_blocked_reason
        if capital <= 0 or fill_price <= 0:
            return
        if config.use_vol_sizing:
            qty = compute_position_size(
                capital,
                fill_price,
                bar_vol,
                config.target_vol,
                config.max_position_pct,
                signal_strength=min(sig_strength / 2.0, 1.0),
                integer_shares=config.integer_shares,
            )
        else:
            qty = np.floor(capital / fill_price) if config.integer_shares else (capital / fill_price)

        if qty <= 0:
            return

        trade_value = qty * fill_price
        med_tv = float(median_tv_arr[bar_idx]) if bar_idx < len(median_tv_arr) else 0.0
        buy_clipped = False
        buy_participation = 0.0
        buy_est_days = 1.0
        buy_unfilled = 0.0

        if config.max_participation_rate is not None:
            cap_res = apply_participation_cap(
                {"ASSET": trade_value},
                {"ASSET": med_tv},
                config.max_participation_rate,
            )
            if cap_res["blocked"]:
                liquidity_blocked_reason = cap_res["blocked_reason"]
                clipped_trade_count += 1
                liquidity_records.append({
                    "date": dates[bar_idx],
                    "type": "BUY",
                    "requested_value": round(trade_value, 2),
                    "filled_value": 0.0,
                    "unfilled_value": round(trade_value, 2),
                    "participation_pct": 0.0,
                    "clipped": True,
                    "est_days": float("inf"),
                })
                return
            buy_clipped = bool(cap_res["clipped_by_name"].get("ASSET", False))
            buy_participation = float(cap_res["participation_by_name"].get("ASSET", 0.0))
            buy_est_days = float(cap_res["days_to_trade"].get("ASSET", 1.0))
            buy_unfilled = float(cap_res["unfilled_remainder"].get("ASSET", 0.0))
            if buy_clipped:
                clipped_trade_count += 1
                capped_val = float(cap_res["filled_orders"].get("ASSET", 0.0))
                qty = np.floor(capped_val / fill_price) if config.integer_shares else (capped_val / fill_price)
                if qty <= 0:
                    return
                trade_value = qty * fill_price
            liquidity_records.append({
                "date": dates[bar_idx],
                "type": "BUY",
                "requested_value": round(trade_value + buy_unfilled, 2),
                "filled_value": round(trade_value, 2),
                "unfilled_value": round(buy_unfilled, 2),
                "participation_pct": round(buy_participation, 2),
                "clipped": buy_clipped,
                "est_days": round(buy_est_days, 2) if np.isfinite(buy_est_days) else float("inf"),
            })
        else:
            buy_participation = (trade_value / med_tv * 100.0) if med_tv > 0 else 0.0
        cost = estimate_execution_cost(
            trade_value,
            float(adv_arr[bar_idx]),
            float(atr_pct_arr[bar_idx]),
            config.base_slippage_bps,
            config.commission_bps,
            price=fill_price,
            include_nse_charges=config.include_nse_charges,
            side="BUY",
        )

        if trade_value + cost > capital:
            scale = capital / (trade_value + cost)
            qty = float(np.floor(qty * scale)) if config.integer_shares else (qty * scale)
            if qty <= 0:
                return
            trade_value = qty * fill_price
            cost = estimate_execution_cost(
                trade_value,
                float(adv_arr[bar_idx]),
                float(atr_pct_arr[bar_idx]),
                config.base_slippage_bps,
                config.commission_bps,
                price=fill_price,
                include_nse_charges=config.include_nse_charges,
                side="BUY",
            )
            if trade_value + cost > capital:
                cost = max(0.0, capital - trade_value)

        capital -= (trade_value + cost)
        total_costs += cost
        position = qty
        entry_price = fill_price
        entry_atr = float(atr_arr[bar_idx])
        peak_price = fill_price
        entry_date = dates[bar_idx]
        entry_bar_idx = bar_idx

        trades.append({
            "date": dates[bar_idx],
            "type": "BUY",
            "price": round(fill_price, 2),
            "shares": round(position, 2),
            "cost": round(cost, 2),
            "regime": regime,
            "reason": "SIGNAL",
            "clipped": buy_clipped,
            "participation_pct": round(buy_participation, 2),
            "est_days_to_trade": round(buy_est_days, 2) if np.isfinite(buy_est_days) else float("inf"),
        })
        signals_log.append({"date": dates[bar_idx], "action": "BUY", "price": fill_price})

    def _execute_sell(bar_idx: int, fill_price: float, regime: str, reason: str) -> None:
        nonlocal capital, position, entry_price, entry_atr, peak_price, entry_date, entry_bar_idx, total_costs
        if position <= 0:
            return
        trade_value = position * fill_price
        cost = estimate_execution_cost(
            trade_value,
            float(adv_arr[bar_idx]),
            float(atr_pct_arr[bar_idx]),
            config.base_slippage_bps,
            config.commission_bps,
            price=fill_price,
            include_nse_charges=config.include_nse_charges,
            side="SELL",
        )
        capital += (trade_value - cost)
        total_costs += cost

        pnl_pct = (fill_price / entry_price - 1.0) * 100.0 if entry_price > 0 else 0.0
        if entry_date is not None and config.calendar is not None:
            hold_days, _ = count_trading_sessions(
                entry_date, dates[bar_idx], available_dates=dates, calendar=config.calendar
            )
        else:
            hold_days = (bar_idx - entry_bar_idx) if entry_bar_idx >= 0 else 0
        hold_days = (dates[bar_idx] - entry_date).days if entry_date else 0
        med_tv_sell = float(median_tv_arr[bar_idx]) if bar_idx < len(median_tv_arr) else 0.0
        sell_participation = (trade_value / med_tv_sell * 100.0) if med_tv_sell > 0 else 0.0
        sell_est_days = estimate_days_to_trade(trade_value, med_tv_sell, config.max_participation_rate)
        sell_clipped = bool(
            config.max_participation_rate is not None
            and config.max_participation_rate > 0
            and med_tv_sell > 0
            and trade_value > med_tv_sell * config.max_participation_rate + 1e-9
        )

        trades.append({
            "date": dates[bar_idx],
            "type": "SELL",
            "price": round(fill_price, 2),
            "shares": round(position, 2),
            "cost": round(cost, 2),
            "pnl_pct": round(pnl_pct, 2),
            "hold_days": hold_days,
            "regime": regime,
            "reason": reason,
            "clipped": sell_clipped,
            "participation_pct": round(sell_participation, 2),
            "est_days_to_trade": round(sell_est_days, 2) if np.isfinite(sell_est_days) else float("inf"),
        })
        signals_log.append({"date": dates[bar_idx], "action": "SELL", "price": fill_price})
        position = 0.0
        entry_price = 0.0
        entry_atr = 0.0
        peak_price = 0.0
        entry_date = None
        entry_bar_idx = -1

    for i in range(lookback, len(df)):
        close_price = float(close_arr[i])
        open_price = float(open_arr[i])
        high_price = float(high_arr[i])
        low_price = float(low_arr[i])
        regime = str(regime_arr[i])

        # Execute deferred t+1 orders at current bar open/close
        if timing != "same_close" and pending_action is not None:
            fill_p = open_price if timing == "next_open" else close_price
            if pending_action == "BUY" and position == 0:
                _execute_buy(i, fill_p, float(vol_arr[i]), pending_signal_strength, regime)
            elif pending_action == "SELL" and position > 0:
                _execute_sell(i, fill_p, regime, pending_reason)
            pending_action = None
            pending_reason = ""

        sig = signal_arr[i]
        rsi_val = float(rsi_arr[i])

        if regime == "bear":
            exit_threshold = config.exit_mc_threshold * 1.01
            rsi_exit = config.rsi_exit - 5
        elif regime == "bull":
            exit_threshold = config.exit_mc_threshold * 0.99
            rsi_exit = config.rsi_exit + 5
        else:
            exit_threshold = config.exit_mc_threshold
            rsi_exit = config.rsi_exit

        # Evaluate signals & exits on bar i
        if position == 0 and sig == 1:
            if timing == "same_close":
                _execute_buy(i, close_price, float(vol_arr[i]), float(signal_strength_arr[i]), regime)
            else:
                pending_action = "BUY"
                pending_signal_strength = float(signal_strength_arr[i])

        elif position > 0:
            peak_price = max(peak_price, high_price if config.check_intraday_stops else close_price)
            exit_reason: Optional[str] = None
            intraday_fill: Optional[float] = None
            stop_probe = low_price if config.check_intraday_stops else close_price

            if config.atr_stop_mult is not None and config.atr_stop_mult > 0 and entry_atr > 0:
                atr_stop_level = entry_price - config.atr_stop_mult * entry_atr
                if stop_probe <= atr_stop_level:
                    exit_reason = "ATR_STOP"
                    if config.check_intraday_stops:
                        intraday_fill = min(open_price, atr_stop_level)

            if exit_reason is None and config.trailing_stop_pct is not None and config.trailing_stop_pct > 0:
                trail_level = peak_price * (1.0 - config.trailing_stop_pct)
                if stop_probe <= trail_level:
                    exit_reason = "TRAILING_STOP"
                    if config.check_intraday_stops:
                        intraday_fill = min(open_price, trail_level)

            if exit_reason is None and config.max_hold_days is not None and config.max_hold_days > 0:
                if (i - entry_bar_idx) >= config.max_hold_days:
                    exit_reason = "MAX_HOLD"

            if exit_reason is None:
                held_bars = i - entry_bar_idx
                if held_bars >= config.min_hold_days:
                    hist_returns = returns_arr[max(0, i - lookback):i]
                    expected_move = monte_carlo_exit_vectorized(
                        hist_returns,
                        config.mc_exit_horizon,
                        config.mc_exit_sims,
                        rng=rng,
                    )
                    if expected_move < exit_threshold:
                        exit_reason = "MONTE_CARLO"
                    elif rsi_val > rsi_exit:
                        exit_reason = "RSI"

            if exit_reason is not None:
                if intraday_fill is not None:
                    _execute_sell(i, max(intraday_fill, 0.01), regime, exit_reason)
                elif timing == "same_close":
                    _execute_sell(i, close_price, regime, exit_reason)
                else:
                    pending_action = "SELL"
                    pending_reason = exit_reason

        equity = (position * close_price + capital) if position > 0 else capital
        equity_curve.append(equity)
        daily_positions.append(position * close_price if position > 0 else 0.0)

    equity_series = pd.Series(equity_curve, index=dates[lookback:], name="Equity")

    position_series = pd.Series(daily_positions, index=dates[lookback:])
    daily_turnover = position_series.diff().abs()
    avg_turnover = float(daily_turnover.mean() / config.initial_capital) if config.initial_capital > 0 else 0.0

    cal = config.calendar
    calendar_warnings: List[str] = []
    calendar_fallback = False
    sessions_per_year = 252.0
    if cal is not None:
        audit = audit_price_dates(dates, cal)
        calendar_warnings = list(audit.warnings)
        calendar_fallback = audit.used_fallback
        sessions_per_year, _ = sessions_per_year_for_range(equity_series.index, cal)
    if config.max_participation_rate is None:
        liquidity_mode = "uncapped"
    elif config.max_participation_rate <= 0:
        liquidity_mode = "blocked"
    else:
        liquidity_mode = "capped"

    return {
        "equity": equity_series,
        "trades": trades,
        "signals": signals_log,
        "final_capital": equity_curve[-1] if equity_curve else config.initial_capital,
        "total_costs": total_costs,
        "avg_daily_turnover": avg_turnover,
        "calendar_warnings": calendar_warnings,
        "calendar_fallback": calendar_fallback,
        "sessions_per_year": sessions_per_year,
        "liquidity_mode": liquidity_mode,
        "participation_rate": config.max_participation_rate,
        "clipped_trade_count": clipped_trade_count,
        "liquidity_records": liquidity_records,
        "liquidity_blocked_reason": liquidity_blocked_reason,
    }


# ------------------------------------------------------------------
# WALK-FORWARD VALIDATION
# ------------------------------------------------------------------

def _score_sharpe(equity: pd.Series) -> float:
    returns = equity.pct_change().dropna()
    if len(returns) < 5 or returns.std() <= 0:
        return -999.0
    return float(np.sqrt(252) * returns.mean() / returns.std())


def _score_wf_equity(equity: pd.Series, objective: str = "sharpe") -> float:
    returns = equity.pct_change().dropna()
    if len(returns) < 5 or (equity <= 0).any():
        return -999.0
    if objective == "total_return":
        return float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    if objective == "calmar":
        total_ret = equity.iloc[-1] / equity.iloc[0] - 1.0
        n_years = max(len(returns) / 252.0, 0.01)
        cagr = (1.0 + total_ret) ** (1.0 / n_years) - 1.0
        max_dd = float((equity / equity.cummax() - 1.0).min())
        return float(cagr / abs(max_dd)) if max_dd < 0 else float(cagr)
    return _score_sharpe(equity)


def run_walk_forward(
    df: pd.DataFrame,
    config: BacktestConfig,
    n_folds: int = 5,
    train_pct: float = 0.7,
    params_to_test: Optional[dict] = None,
    min_trades: int = 2,
    objective: str = "sharpe",
    window_mode: str = "rolling",
) -> dict:
    """
    Split data into rolling or expanding folds, optimize strategy exit/risk
    parameters on each training slice, and evaluate the selected parameters
    out-of-sample.
    """
    if window_mode not in ("rolling", "expanding"):
        raise ValueError(
            f"Unsupported window_mode '{window_mode}'. Expected 'rolling' or 'expanding'."
        )

    n = len(df)
    fold_size = n // max(n_folds, 1)
    results = []
    oos_equities = []

    if params_to_test is None:
        params_to_test = {
            "exit_mc_threshold": [1.00, 1.005, 1.01],
            "rsi_exit": [65, 70, 75],
        }

    mc_candidates = params_to_test.get("exit_mc_threshold", [config.exit_mc_threshold])
    rsi_candidates = params_to_test.get("rsi_exit", [config.rsi_exit])

    for fold in range(n_folds):
        rolling_start = fold * fold_size
        start_idx = 0 if window_mode == "expanding" else rolling_start
        end_idx = min(rolling_start + fold_size + config.lookback, n)

        if end_idx - start_idx < 50:
            continue

        fold_data = df.iloc[start_idx:end_idx].copy()
        if window_mode == "expanding":
            # Keep each test slice aligned with the rolling fold while growing
            # the training slice from the initial bar.
            fold_len = end_idx - rolling_start
            split_idx = rolling_start + int(fold_len * train_pct)
        else:
            split_idx = int(len(fold_data) * train_pct)

        train_data = fold_data.iloc[:split_idx]
        test_data = fold_data.iloc[split_idx:]

        if len(test_data) < 25:
            continue

        train_lookback = min(config.lookback, max(15, len(train_data) // 3))
        test_lookback = min(config.lookback, max(15, len(test_data) // 3))

        best_cfg = replace(
            config,
            mc_exit_sims=min(config.mc_exit_sims, 150),
            lookback=train_lookback,
        )

        best_train_score = -1e9
        best_mc = config.exit_mc_threshold
        best_rsi = config.rsi_exit
        fallback_score = -1e9
        fallback_mc = config.exit_mc_threshold
        fallback_rsi = config.rsi_exit
        found_qualified = False

        if len(train_data) >= train_lookback + 15:
            for mc_th in mc_candidates:
                for rsi_th in rsi_candidates:
                    cand_cfg = replace(best_cfg, exit_mc_threshold=mc_th, rsi_exit=rsi_th)
                    train_bt = run_backtest(train_data, cand_cfg)
                    score = _score_wf_equity(train_bt["equity"], objective=objective)
                    n_entries = sum(1 for t in train_bt["trades"] if t["type"] == "BUY")
                    if score > fallback_score:
                        fallback_score = score
                        fallback_mc = mc_th
                        fallback_rsi = rsi_th
                    if n_entries >= min_trades and score > best_train_score:
                        best_train_score = score
                        best_mc = mc_th
                        best_rsi = rsi_th
                        found_qualified = True

        if not found_qualified:
            best_mc = fallback_mc
            best_rsi = fallback_rsi

        oos_cfg = replace(
            config,
            exit_mc_threshold=best_mc,
            rsi_exit=best_rsi,
            lookback=test_lookback,
        )

        bt = run_backtest(test_data, oos_cfg)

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
            "test_start": test_data.index[test_lookback if test_lookback < len(test_data) else 0].strftime("%Y-%m-%d"),
            "test_end": test_data.index[-1].strftime("%Y-%m-%d"),
            "best_mc_thresh": best_mc,
            "best_rsi_exit": best_rsi,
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
        "window_mode": window_mode,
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
    block_size: int = 5,
    risk_free_rate: float = 0.0,
    n_trials: int = 1,
) -> dict:
    """
    Block-bootstrap confidence interval and Deflated Sharpe p-value for annualized Sharpe ratio.

    Uses contiguous circular blocks (`block_size`) to preserve return autocorrelation
    and volatility clustering, plus Bailey & Lopez de Prado Probabilistic/Deflated
    Sharpe calculation accounting for skewness, kurtosis, and `n_trials`.
    """
    returns_arr = returns.values
    n = len(returns_arr)
    rng = np.random.default_rng(seed)
    daily_rf = risk_free_rate / 252.0
    excess_arr = returns_arr - daily_rf

    if block_size > 1 and n > block_size:
        n_blocks = int(np.ceil(n / block_size))
        starts = rng.integers(0, n, size=(n_bootstrap, n_blocks))
        offsets = np.arange(block_size)
        block_idx = (starts[:, :, None] + offsets[None, None, :]) % n
        indices = block_idx.reshape(n_bootstrap, n_blocks * block_size)[:, :n]
    else:
        indices = rng.integers(0, n, size=(n_bootstrap, n))

    samples = excess_arr[indices]
    mus = samples.mean(axis=1)
    sigmas = samples.std(axis=1)
    sharpe_samples = np.where(sigmas > 0, np.sqrt(252) * mus / sigmas, 0.0)

    obs_std = float(excess_arr.std())
    obs_sharpe = float(np.sqrt(252) * excess_arr.mean() / obs_std) if obs_std > 0 else 0.0

    # Probabilistic / Deflated Sharpe adjustment for skewness, kurtosis, and multiple trials
    skew = float(sp_stats.skew(excess_arr)) if n > 2 else 0.0
    kurt = float(sp_stats.kurtosis(excess_arr, fisher=False)) if n > 3 else 3.0
    sr_daily = obs_sharpe / np.sqrt(252)
    sr_thresh = 0.0
    if n_trials > 1:
        euler_gamma = 0.5772156649
        z1 = float(sp_stats.norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(sp_stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e)))
        sr_thresh = float(np.std(sharpe_samples) / np.sqrt(252)) * (
            (1.0 - euler_gamma) * z1 + euler_gamma * z2
        )

    denom_sq = max(1e-9, 1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily ** 2))
    psr_z = ((sr_daily - sr_thresh) * np.sqrt(max(n - 1, 1))) / np.sqrt(denom_sq)
    deflated_p_value = float(1.0 - sp_stats.norm.cdf(psr_z))

    alpha = (1 - confidence) / 2
    ci_low = float(np.percentile(sharpe_samples, alpha * 100))
    ci_high = float(np.percentile(sharpe_samples, (1 - alpha) * 100))
    p_value = float(np.mean(sharpe_samples <= 0))

    return {
        "sharpe_mean": round(float(np.mean(sharpe_samples)), 3),
        "sharpe_median": round(float(np.median(sharpe_samples)), 3),
        "observed_sharpe": round(obs_sharpe, 3),
        "ci_low": round(ci_low, 3),
        "ci_high": round(ci_high, 3),
        "p_value": round(p_value, 4),
        "deflated_p_value": round(deflated_p_value, 4),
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

def preprocess_universe(
    universe_data: Dict[str, pd.DataFrame],
    ma_fast: int = 20,
    ma_slow: int = 50,
    weights: tuple = (1.0, 1.0, 1.0),
    quality_filter: bool = True,
    regime_aware: bool = True,
    min_bars: int = 60,
    use_wilder_rsi: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Compute features, regimes, and signals once for all valid stocks in a universe."""
    processed: Dict[str, pd.DataFrame] = {}
    for ticker, raw_df in universe_data.items():
        try:
            feat_df = compute_features(raw_df, ma_fast, ma_slow, use_wilder_rsi=use_wilder_rsi)
            if len(feat_df) < min_bars:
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
            processed[ticker] = sig_df
        except Exception as exc:
            logger.warning(
                "Skipping %s during universe preprocessing: %s",
                safe_log_value(ticker),
                safe_log_value(exc),
            )
            continue
    return processed


def rank_universe_cross_sectional(
    universe_data: Dict[str, pd.DataFrame],
    top_n: int = 5,
    ma_fast: int = 20,
    ma_slow: int = 50,
    weights: tuple = (1.0, 1.0, 1.0),
    quality_filter: bool = True,
    regime_aware: bool = True,
    standardize_cross_sectional: bool = True,
    preprocessed_universe: Optional[Dict[str, pd.DataFrame]] = None,
    use_wilder_rsi: bool = True,
) -> pd.DataFrame:
    """
    Rank all stocks in the universe by multi-factor signal strength and optional
    cross-sectional percentile/z-score standardization to break zero-score ties.
    """
    processed = (
        preprocessed_universe
        if preprocessed_universe is not None
        else preprocess_universe(
            universe_data, ma_fast, ma_slow, weights,
            quality_filter=quality_filter, regime_aware=regime_aware, min_bars=60,
            use_wilder_rsi=use_wilder_rsi,
        )
    )

    rankings = []
    for ticker, sig_df in processed.items():
        try:
            raw_df = universe_data.get(ticker, sig_df)
            latest = sig_df.iloc[-1]
            recent_5d = sig_df.tail(5)

            rankings.append({
                "ticker": ticker,
                "name": STOCK_UNIVERSE.get(ticker, ticker),
                "sector": STOCK_SECTORS.get(ticker, "Other"),
                "price": round(float(latest["Close"]), 2),
                "signal_strength": round(float(latest["signal_strength"]), 3),
                "signal": int(latest["signal"]),
                "RSI": round(float(latest["RSI"]), 1),
                "volatility": round(float(latest["volatility_20d"]) * 100, 1),
                "regime": str(latest["trend_regime"]),
                "vol_regime": str(latest["vol_regime"]),
                "ma_spread": round(float(latest["ma_spread"]), 2),
                "vol_z": round(float(latest["vol_z"]), 2),
                "rolling_sharpe": round(float(latest["rolling_sharpe"]), 2),
                "5d_avg_signal": round(float(recent_5d["signal_strength"].mean()), 3),
                "return_20d": round(float(raw_df["Close"].pct_change(20).iloc[-1]) * 100, 2),
            })
        except Exception as exc:
            logger.warning(
                "Skipping %s during cross-sectional ranking: %s",
                safe_log_value(ticker),
                safe_log_value(exc),
            )
            continue

    if not rankings:
        return pd.DataFrame()

    rank_df = pd.DataFrame(rankings)

    if standardize_cross_sectional and len(rank_df) > 1:
        mom_pct = rank_df["ma_spread"].rank(pct=True)
        mr_pct = (-rank_df["RSI"]).rank(pct=True)
        vol_pct = rank_df["vol_z"].rank(pct=True)
        w_sum = max(sum(weights), 1e-6)
        cs_score = (
            weights[0] * mom_pct + weights[1] * mr_pct + weights[2] * vol_pct
        ) / w_sum
        rank_df["cs_score"] = cs_score.round(3)
        # Blend discrete rule score with continuous cross-sectional rank to avoid ties
        rank_df["signal_strength"] = (rank_df["signal_strength"] + cs_score).round(3)
    else:
        rank_df["cs_score"] = rank_df["signal_strength"]

    rank_df = rank_df.sort_values(
        ["signal_strength", "cs_score"], ascending=[False, False]
    ).reset_index(drop=True)
    rank_df["rank"] = range(1, len(rank_df) + 1)
    return rank_df


def apply_sector_cap(
    weights: Dict[str, float],
    max_sector_weight: float = 0.40,
) -> Dict[str, float]:
    """Cap aggregate weight per NSE sector and redistribute excess proportionally."""
    if not weights or max_sector_weight <= 0 or max_sector_weight >= 1.0:
        return weights

    sectors = {t: STOCK_SECTORS.get(t, "Other") for t in weights}
    unique_sectors = set(sectors.values())
    if len(unique_sectors) * max_sector_weight < 1.0 - 1e-6:
        # Infeasible cap for the current set of sectors; return normalized weights
        total = sum(weights.values())
        return {t: w / total for t, w in weights.items()} if total > 0 else weights

    capped = dict(weights)
    for _ in range(10):
        sec_totals: Dict[str, float] = {}
        for t, w in capped.items():
            s = sectors[t]
            sec_totals[s] = sec_totals.get(s, 0.0) + w

        over = {s for s, tot in sec_totals.items() if tot > max_sector_weight + 1e-6}
        if not over:
            break

        excess = 0.0
        for s in over:
            scale = max_sector_weight / sec_totals[s]
            excess += sec_totals[s] - max_sector_weight
            for t, sec in sectors.items():
                if sec == s:
                    capped[t] *= scale

        under_sum = sum(w for t, w in capped.items() if sectors[t] not in over)
        if under_sum <= 0:
            break
        for t in capped:
            if sectors[t] not in over:
                capped[t] += excess * (capped[t] / under_sum)

    total = sum(capped.values())
    return {t: float(w / total) for t, w in capped.items()} if total > 0 else capped


def _shrunk_covariance(universe_data: Dict[str, pd.DataFrame], tickers: List[str], window: int = 120) -> Optional[np.ndarray]:
    """Compute diagonal-shrunk annualized return covariance matrix for `tickers`."""
    rets = {}
    for t in tickers:
        if t in universe_data and len(universe_data[t]) > 20:
            rets[t] = universe_data[t]["Close"].pct_change().dropna().tail(window)
    if len(rets) < len(tickers):
        return None
    df_ret = pd.concat(rets, axis=1, join="inner").dropna()
    if len(df_ret) < 20:
        return None
    sample_cov = df_ret[tickers].cov().values * 252.0
    diag_cov = np.diag(np.diag(sample_cov))
    return 0.8 * sample_cov + 0.2 * diag_cov


def construct_portfolio_weights(
    rank_df: pd.DataFrame,
    universe_data: Dict[str, pd.DataFrame],
    method: str = "inverse_vol",
    top_n: int = 5,
    max_sector_weight: Optional[float] = None,
) -> Dict[str, float]:
    """
    Compute portfolio weights for the top-N ranked stocks.

    Supported methods:
      - `equal_weight`: 1/N
      - `inverse_vol`: inverse 60d realized volatility
      - `signal_weighted`: proportional to signal strength
      - `min_variance`: minimum-variance portfolio via shrunk covariance
      - `risk_parity`: equal risk contribution portfolio via shrunk covariance
    """
    if rank_df.empty or top_n <= 0:
        return {}

    top = rank_df.head(top_n)
    tickers = top["ticker"].tolist()
    if not tickers:
        return {}

    def _inverse_vol_weights() -> Dict[str, float]:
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
        return {t: v / total for t, v in inv_vols.items()}

    if method == "equal_weight":
        w = {t: 1.0 / len(tickers) for t in tickers}

    elif method == "inverse_vol":
        w = _inverse_vol_weights()

    elif method == "signal_weighted":
        strengths = dict(zip(top["ticker"], top["signal_strength"]))
        total = sum(strengths.values())
        if total > 0:
            w = {t: s / total for t, s in strengths.items()}
        else:
            w = {t: 1.0 / len(tickers) for t in tickers}

    elif method in {"min_variance", "risk_parity"}:
        cov = _shrunk_covariance(universe_data, tickers)
        n_assets = len(tickers)
        if cov is None or n_assets < 2:
            w = _inverse_vol_weights()
        else:
            x0 = np.full(n_assets, 1.0 / n_assets)
            bounds = [(0.0, 1.0)] * n_assets
            constraints = [{"type": "eq", "fun": lambda x: np.sum(x) - 1.0}]

            if method == "min_variance":
                def obj(x: np.ndarray) -> float:
                    return float(x @ cov @ x)
            else:
                def obj(x: np.ndarray) -> float:
                    port_var = float(x @ cov @ x)
                    if port_var <= 1e-12:
                        return 0.0
                    mrc = cov @ x
                    rc = x * mrc / np.sqrt(port_var)
                    target_rc = np.sqrt(port_var) / n_assets
                    return float(np.sum((rc - target_rc) ** 2))

            res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=constraints)
            if res.success and np.sum(res.x) > 0:
                norm_x = np.maximum(res.x, 0.0)
                norm_x /= np.sum(norm_x)
                w = {t: float(val) for t, val in zip(tickers, norm_x)}
            else:
                w = _inverse_vol_weights()
    else:
        w = {t: 1.0 / len(tickers) for t in tickers}

    if max_sector_weight is not None:
        w = apply_sector_cap(w, max_sector_weight=max_sector_weight)

    return w


# ------------------------------------------------------------------
# PERFORMANCE ANALYTICS
# ------------------------------------------------------------------

def compute_metrics(
    equity: pd.Series,
    initial_capital: float = 100000.0,
    benchmark_returns: Optional[pd.Series] = None,
    risk_free_rate: float = 0.0,
    trading_days_per_year: Optional[float] = None,
    calendar: Optional[ExchangeCalendar] = None,
) -> dict:
    """Compute return, risk, drawdown, and benchmark-relative analytics.

    Equity at or below zero counts as a total loss, so the drawdown never exceeds 100%.
    """
    equity = equity.clip(lower=0.0)
    if len(equity) < 3 or equity.iloc[0] <= 0:
        return {}

    # A return measured from zero equity is undefined (inf or NaN), so leave it out.
    returns = equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if len(returns) < 2:
        return {}

    if trading_days_per_year is not None and trading_days_per_year > 0:
        ann_days = float(trading_days_per_year)
    elif calendar is not None:
        ann_days, _ = sessions_per_year_for_range(equity.index, calendar)
    else:
        ann_days = 252.0

    daily_rf = risk_free_rate / ann_days
    excess_returns = returns - daily_rf

    total_ret = equity.iloc[-1] / equity.iloc[0] - 1.0
    n_years = len(returns) / ann_days
    cagr = (1.0 + total_ret) ** (1.0 / max(n_years, 0.01)) - 1.0

    sharpe = np.sqrt(ann_days) * excess_returns.mean() / returns.std() if returns.std() > 0 else 0.0

    downside = excess_returns[excess_returns < 0]
    sortino_denom = downside.std() if len(downside) > 0 else returns.std()
    sortino = np.sqrt(ann_days) * excess_returns.mean() / sortino_denom if sortino_denom > 0 else 0.0

    drawdown = equity / equity.cummax() - 1.0
    max_dd = drawdown.min()

    # Underwater drawdown episode durations (in trading bars)
    underwater = drawdown < 0
    dd_durations: List[int] = []
    cur_len = 0
    for is_uw in underwater.values:
        if is_uw:
            cur_len += 1
        elif cur_len > 0:
            dd_durations.append(cur_len)
            cur_len = 0
    if cur_len > 0:
        dd_durations.append(cur_len)
    max_dd_days = int(max(dd_durations)) if dd_durations else 0
    avg_dd_days = round(float(np.mean(dd_durations)), 1) if dd_durations else 0.0

    calmar = cagr / abs(max_dd) if abs(max_dd) > 0 else 0.0
    win_rate = (returns > 0).sum() / len(returns) * 100.0

    gross_profit = returns[returns > 0].sum()
    gross_loss = abs(returns[returns < 0].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    p95 = np.percentile(returns, 95)
    p5 = abs(np.percentile(returns, 5))
    tail_ratio = p95 / p5 if p5 > 0 else float("inf")

    var_95 = float(np.percentile(returns, 5))
    tail_losses = returns[returns <= var_95]
    cvar_95 = float(tail_losses.mean()) if len(tail_losses) > 0 else var_95

    ann_vol = returns.std() * np.sqrt(ann_days)

    metrics = {
        "Total Return (%)": round(float(total_ret * 100), 2),
        "CAGR (%)": round(float(cagr * 100), 2),
        "Ann. Volatility (%)": round(float(ann_vol * 100), 2),
        "Sharpe Ratio": round(float(sharpe), 2),
        "Sortino Ratio": round(float(sortino), 2),
        "Max Drawdown (%)": round(float(max_dd * 100), 2),
        "Max Drawdown Days": max_dd_days,
        "Avg Drawdown Days": avg_dd_days,
        "Calmar Ratio": round(float(calmar), 2),
        "Daily Win Rate (%)": round(float(win_rate), 1),
        "Profit Factor": round(float(profit_factor), 2),
        "Tail Ratio": round(float(tail_ratio), 2),
        "VaR (95%) (%)": round(var_95 * 100.0, 2),
        "CVaR (95%) (%)": round(cvar_95 * 100.0, 2),
    }

    if benchmark_returns is not None:
        aligned = pd.concat([returns, benchmark_returns], axis=1, join="inner").dropna()
        if len(aligned) > 10:
            aligned.columns = ["strategy", "benchmark"]
            cov = np.cov(aligned["strategy"], aligned["benchmark"])
            beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
            alpha = (
                (aligned["strategy"].mean() - daily_rf)
                - beta * (aligned["benchmark"].mean() - daily_rf)
            ) * ann_days

            active_returns = aligned["strategy"] - aligned["benchmark"]
            tracking_error = active_returns.std() * np.sqrt(ann_days)
            info_ratio = (active_returns.mean() * ann_days) / tracking_error if tracking_error > 0 else 0.0

            metrics["Beta"] = round(float(beta), 2)
            metrics["Alpha (ann.)"] = round(float(alpha * 100), 2)
            metrics["Information Ratio"] = round(float(info_ratio), 2)
            metrics["Tracking Error (%)"] = round(float(tracking_error * 100), 2)

    return metrics


def compute_top_drawdowns(equity: pd.Series, top_k: int = 5) -> pd.DataFrame:
    """Identify the top-K worst underwater drawdown episodes with peak, trough, recovery, and duration."""
    if equity is None or len(equity) < 2:
        return pd.DataFrame(columns=["Peak Date", "Trough Date", "Recovery Date", "Depth (%)", "Duration (bars)"])

    peak_series = equity.cummax()
    dd = equity / peak_series - 1.0
    episodes = []
    in_ep = False
    peak_idx = equity.index[0]
    trough_idx = equity.index[0]
    min_dd = 0.0
    dur = 0

    for idx, val in dd.items():
        if val < 0:
            if not in_ep:
                in_ep = True
                pos = equity.index.get_loc(idx)
                peak_idx = equity.index[max(0, int(pos) - 1)] if isinstance(pos, int) else idx
                trough_idx = idx
                min_dd = float(val)
                dur = 1
            else:
                dur += 1
                if float(val) < min_dd:
                    min_dd = float(val)
                    trough_idx = idx
        elif in_ep:
            episodes.append({
                "Peak Date": peak_idx.strftime("%Y-%m-%d") if hasattr(peak_idx, "strftime") else str(peak_idx),
                "Trough Date": trough_idx.strftime("%Y-%m-%d") if hasattr(trough_idx, "strftime") else str(trough_idx),
                "Recovery Date": idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx),
                "Depth (%)": round(min_dd * 100.0, 2),
                "Duration (bars)": dur,
            })
            in_ep = False

    if in_ep:
        episodes.append({
            "Peak Date": peak_idx.strftime("%Y-%m-%d") if hasattr(peak_idx, "strftime") else str(peak_idx),
            "Trough Date": trough_idx.strftime("%Y-%m-%d") if hasattr(trough_idx, "strftime") else str(trough_idx),
            "Recovery Date": "Ongoing",
            "Depth (%)": round(min_dd * 100.0, 2),
            "Duration (bars)": dur,
        })

    if not episodes:
        return pd.DataFrame(columns=["Peak Date", "Trough Date", "Recovery Date", "Depth (%)", "Duration (bars)"])

    return pd.DataFrame(episodes).sort_values("Depth (%)").head(top_k).reset_index(drop=True)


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
    preprocessed_universe: Optional[Dict[str, pd.DataFrame]] = None,
    use_wilder_rsi: bool = True,
) -> dict:
    """Compute rolling cross-sectional Spearman rank Information Coefficient using aligned matrices."""
    if forward_days is None:
        forward_days = [5, 10, 20]

    processed = (
        preprocessed_universe
        if preprocessed_universe is not None
        else preprocess_universe(
            universe_data, ma_fast, ma_slow, weights,
            quality_filter=quality_filter, regime_aware=regime_aware, min_bars=100,
            use_wilder_rsi=use_wilder_rsi,
        )
    )

    if len(processed) < 5:
        return {"error": "Not enough stocks with valid data"}

    sig_mat = pd.DataFrame({t: df["signal_strength"] for t, df in processed.items()}).sort_index()
    close_mat = pd.DataFrame({t: df["Close"] for t, df in processed.items()}).sort_index()
    sig_vals = sig_mat.values
    dates = sig_mat.index

    results = {}
    for fwd in forward_days:
        if len(dates) <= rolling_window + fwd:
            continue

        fwd_ret_mat = np.log(close_mat.shift(-fwd) / close_mat).values
        ic_series = []
        ic_dates = []

        for i in range(rolling_window, len(dates) - fwd):
            s_row = sig_vals[i]
            r_row = fwd_ret_mat[i]
            valid = np.isfinite(s_row) & np.isfinite(r_row)
            if valid.sum() >= 5:
                s_sub = s_row[valid]
                r_sub = r_row[valid]
                if np.std(s_sub) > 0 and np.std(r_sub) > 0:
                    corr, _ = sp_stats.spearmanr(s_sub, r_sub)
                    if not np.isnan(corr):
                        ic_series.append(corr)
                        ic_dates.append(dates[i])

        if ic_series:
            ic_arr = np.array(ic_series)
            avg_ic = float(np.mean(ic_arr))
            ic_std = float(np.std(ic_arr))
            n_obs = len(ic_arr)
            t_stat_naive = avg_ic / (ic_std / np.sqrt(n_obs)) if ic_std > 0 else 0.0

            # Newey-West HAC standard error to correct overlapping-horizon autocorrelation
            max_lags = min(max(1, fwd - 1), max(1, n_obs // 4))
            demean = ic_arr - avg_ic
            nw_var = float(np.mean(demean ** 2))
            for lag in range(1, max_lags + 1):
                bartlett_w = 1.0 - lag / (max_lags + 1.0)
                gamma_k = float(np.mean(demean[lag:] * demean[:-lag]))
                nw_var += 2.0 * bartlett_w * gamma_k
            se_nw = np.sqrt(max(nw_var, 1e-12) / n_obs)
            t_stat_hac = avg_ic / se_nw if se_nw > 0 else 0.0

            hit_rate = float(np.mean(ic_arr > 0) * 100)

            results[f"{fwd}d"] = {
                "ic_series": pd.Series(ic_arr, index=ic_dates),
                "avg_ic": round(avg_ic, 4),
                "ic_std": round(ic_std, 4),
                "t_stat": round(float(t_stat_hac), 2),
                "t_stat_naive": round(float(t_stat_naive), 2),
                "hit_rate": round(hit_rate, 1),
                "is_significant": bool(abs(t_stat_hac) > 2.0),
                "n_observations": n_obs,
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
        config = replace(
            base_config,
            base_slippage_bps=total_cost // 2,
            commission_bps=total_cost - total_cost // 2,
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
    cost_bps: float = 15.0,
    short_borrow_bps_pa: float = 100.0,
    rank_buffer: int = 0,
    preprocessed_universe: Optional[Dict[str, pd.DataFrame]] = None,
    use_wilder_rsi: bool = True,
) -> dict:
    """
    Dollar-neutral cross-sectional long-short portfolio backtest with turnover
    transaction costs, short-borrow drag, and matrix-aligned return calculation.
    """
    processed = (
        preprocessed_universe
        if preprocessed_universe is not None
        else preprocess_universe(
            universe_data, ma_fast, ma_slow, weights,
            quality_filter=quality_filter, regime_aware=regime_aware, min_bars=100,
            use_wilder_rsi=use_wilder_rsi,
        )
    )

    if len(processed) < top_n + bottom_n:
        return {"error": "Not enough stocks"}

    sig_mat = pd.DataFrame({t: df["signal_strength"] for t, df in processed.items()}).sort_index()
    close_mat = pd.DataFrame({t: df["Close"] for t, df in processed.items()}).sort_index()
    common_mask = sig_mat.notna().sum(axis=1) >= (top_n + bottom_n)
    sig_mat = sig_mat.loc[common_mask]
    close_mat = close_mat.loc[sig_mat.index]

    if len(sig_mat) < rebalance_freq + 10:
        return {"error": "Not enough common dates"}

    log_ret_mat = np.log(close_mat / close_mat.shift(1))
    ref_dates = sig_mat.index

    ls_returns = []
    long_returns = []
    short_returns = []
    ls_dates = []
    rebalance_log = []
    prev_longs: set = set()
    prev_shorts: set = set()
    total_cost_drag = 0.0
    turnover_list = []
    daily_borrow_cost = (short_borrow_bps_pa / 10000.0) / 252.0

    for i in range(0, len(ref_dates) - rebalance_freq, rebalance_freq):
        rebal_date = ref_dates[i]
        row_scores = sig_mat.iloc[i].dropna()
        if len(row_scores) < top_n + bottom_n:
            continue

        sorted_tickers = row_scores.sort_values(ascending=False).index.tolist()
        scores = row_scores.to_dict()
        if rank_buffer > 0 and (prev_longs or prev_shorts):
            long_keep_cutoff = min(len(sorted_tickers), top_n + rank_buffer)
            short_keep_cutoff = max(0, len(sorted_tickers) - bottom_n - rank_buffer)
            long_eligible = set(sorted_tickers[:long_keep_cutoff])
            short_eligible = set(sorted_tickers[short_keep_cutoff:])

            kept_longs = [t for t in sorted_tickers if t in prev_longs and t in long_eligible][:top_n]
            for t in sorted_tickers:
                if len(kept_longs) >= top_n:
                    break
                if t not in kept_longs:
                    kept_longs.append(t)
            longs = kept_longs

            kept_shorts = [
                t for t in reversed(sorted_tickers)
                if t in prev_shorts and t in short_eligible and t not in longs
            ][:bottom_n]
            for t in reversed(sorted_tickers):
                if len(kept_shorts) >= bottom_n:
                    break
                if t not in kept_shorts and t not in longs:
                    kept_shorts.append(t)
            shorts = kept_shorts
        else:
            longs = sorted_tickers[:top_n]
            shorts = sorted_tickers[-bottom_n:]

        long_set = set(longs)
        short_set = set(shorts)
        long_turnover = 1.0 if not prev_longs else len(long_set - prev_longs) / max(len(long_set), 1)
        short_turnover = 1.0 if not prev_shorts else len(short_set - prev_shorts) / max(len(short_set), 1)
        prev_longs = long_set
        prev_shorts = short_set

        rebal_cost = (long_turnover + short_turnover) * 2.0 * (cost_bps / 10000.0)
        turnover_list.append((long_turnover + short_turnover) / 2.0)

        rebalance_log.append({
            "date": rebal_date.strftime("%Y-%m-%d"),
            "longs": [t.replace(".NS", "") for t in longs],
            "shorts": [t.replace(".NS", "") for t in shorts],
            "long_avg_score": round(float(np.mean([scores[t] for t in longs])), 3),
            "short_avg_score": round(float(np.mean([scores[t] for t in shorts])), 3),
            "turnover_pct": round((long_turnover + short_turnover) * 50.0, 1),
        })

        end_idx = min(i + rebalance_freq, len(ref_dates) - 1) + 1
        period_long = log_ret_mat.iloc[i + 1:end_idx][longs].mean(axis=1)
        period_short = log_ret_mat.iloc[i + 1:end_idx][shorts].mean(axis=1)
        valid_mask = period_long.notna() & period_short.notna()
        valid_dates = period_long.index[valid_mask]

        for day_offset, dt in enumerate(valid_dates):
            avg_long = float(period_long.loc[dt])
            avg_short = float(period_short.loc[dt])
            day_cost = daily_borrow_cost + (rebal_cost if day_offset == 0 else 0.0)
            total_cost_drag += day_cost
            ls_returns.append(avg_long - avg_short - day_cost)
            long_returns.append(avg_long)
            short_returns.append(avg_short)
            ls_dates.append(dt)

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
    ls_metrics = compute_metrics(ls_equity_s, initial_capital=initial_capital)

    return {
        "ls_equity": ls_equity_s,
        "long_equity": long_equity_s,
        "ls_returns": ls_series,
        "long_returns": long_series,
        "short_returns": short_series,
        "rebalance_log": rebalance_log,
        "metrics": ls_metrics,
        "sharpe": round(float(sharpe), 2),
        "total_return": round(float(total_ret), 2),
        "cagr": round(float(cagr), 2),
        "max_dd": round(float(max_dd), 2),
        "n_rebalances": len(rebalance_log),
        "avg_daily_ls_return": round(float(ls_series.mean() * 10000), 2),
        "total_cost_drag_pct": round(float(total_cost_drag * 100), 2),
        "avg_turnover_pct": round(float(np.mean(turnover_list) * 100) if turnover_list else 0.0, 1),
    }


def run_portfolio_backtest(
    universe_data: Dict[str, pd.DataFrame],
    ma_fast: int = 20,
    ma_slow: int = 50,
    weights: tuple = (1.0, 1.0, 1.0),
    top_n: int = 5,
    method: str = "inverse_vol",
    rebalance_freq: int = 20,
    initial_capital: float = 100000.0,
    quality_filter: bool = True,
    regime_aware: bool = True,
    cost_bps: float = 15.0,
    risk_free_rate: float = 0.0,
    max_sector_weight: Optional[float] = None,
    preprocessed_universe: Optional[Dict[str, pd.DataFrame]] = None,
    use_wilder_rsi: bool = True,
    target_vol: Optional[float] = None,
    max_leverage: float = 1.0,
    regime_scale: bool = False,
    rank_buffer: int = 0,
    execution_timing: str = "close",
    include_nse_charges: bool = False,
    calendar: Optional[ExchangeCalendar] = None,
    scheduled_rebalance_dates: Optional[List[object]] = None,
    max_participation_rate: Optional[float] = None,
    liquidity_lookback: int = 20,
) -> dict:
    """
    Historical cross-sectional long-only portfolio backtest supporting
    `equal_weight`, `inverse_vol`, `signal_weighted`, `min_variance`, and `risk_parity`,
    with optional portfolio volatility targeting and universe regime exposure scaling.
    """
    if universe_data:
        validate_ticker_count(list(universe_data.keys()), context="portfolio backtest")
        for sym, frame in universe_data.items():
            validate_series_rows(frame, ticker=sym)
    processed = (
        preprocessed_universe
        if preprocessed_universe is not None
        else preprocess_universe(
            universe_data, ma_fast, ma_slow, weights,
            quality_filter=quality_filter, regime_aware=regime_aware, min_bars=100,
            use_wilder_rsi=use_wilder_rsi,
        )
    )

    if len(processed) < max(top_n, 2):
        return {"error": "Not enough stocks"}

    all_indices = [df.index for df in processed.values()]
    common_start = max(idx.min() for idx in all_indices)
    common_end = min(idx.max() for idx in all_indices)
    ref_dates = processed[list(processed.keys())[0]].loc[common_start:common_end].index

    if len(ref_dates) < rebalance_freq + 10:
        return {"error": "Not enough common dates"}

    port_returns = []
    port_dates = []
    prev_weights: Dict[str, float] = {}
    rebalance_log = []
    rebalance_shifts = []
    exposures = []
    regime_multipliers = {"bull": 1.0, "neutral": 0.75, "bear": 0.45}
    rolling_tv = {t: compute_rolling_median_traded_value(df, window=liquidity_lookback) for t, df in processed.items()}
    pending_orders: Dict[str, float] = {}
    clipped_trade_count = 0
    latest_participation: Dict[str, float] = {}
    latest_days_to_trade: Dict[str, float] = {}
    liquidity_blocked_reason = ""

    active_cal = calendar
    calendar_warnings: List[str] = []
    calendar_fallback = False
    if active_cal is not None:
        audit = audit_price_dates(ref_dates, active_cal)
        calendar_warnings = list(audit.warnings)
        calendar_fallback = audit.used_fallback

    if scheduled_rebalance_dates:
        cal_for_res = active_cal or NSE_CALENDAR
        date_to_pos = {d.date(): idx for idx, d in enumerate(ref_dates)}
        rebal_windows: List[tuple[int, int]] = []
        resolved_indices: List[int] = []
        for req in scheduled_rebalance_dates:
            res = resolve_rebalance_date(req, available_dates=ref_dates, calendar=cal_for_res)
            if res.used_fallback:
                calendar_fallback = True
            if res.resolved_date is not None and res.resolved_date in date_to_pos:
                pos = date_to_pos[res.resolved_date]
                if pos < len(ref_dates) - 1:
                    resolved_indices.append(pos)
                    if res.shifted:
                        rebalance_shifts.append({
                            "requested": res.requested_date.isoformat(),
                            "resolved": res.resolved_date.isoformat(),
                            "reason": res.shift_reason,
                        })
        resolved_indices = sorted(set(resolved_indices))
        for k, pos in enumerate(resolved_indices):
            next_pos = resolved_indices[k + 1] if k + 1 < len(resolved_indices) else len(ref_dates) - 1
            rebal_windows.append((pos, next_pos))
    else:
        rebal_windows = [
            (i, min(i + rebalance_freq, len(ref_dates) - 1))
            for i in range(0, len(ref_dates) - rebalance_freq, rebalance_freq)
        ]

    for i, window_end in rebal_windows:
        rebal_date = ref_dates[i]

        rows = []
        sub_universe = {}
        for ticker, df in processed.items():
            if rebal_date in df.index:
                rows.append({
                    "ticker": ticker,
                    "signal_strength": float(df.loc[rebal_date, "signal_strength"]),
                })
                sub_universe[ticker] = df.loc[:rebal_date]

        if len(rows) < top_n:
            continue

        snap_df = pd.DataFrame(rows).sort_values("signal_strength", ascending=False).reset_index(drop=True)
        if rank_buffer > 0 and prev_weights:
            sorted_tickers = snap_df["ticker"].tolist()
            keep_cutoff = min(len(sorted_tickers), top_n + rank_buffer)
            eligible = set(sorted_tickers[:keep_cutoff])
            prev_set = set(prev_weights)
            selected = [t for t in sorted_tickers if t in prev_set and t in eligible][:top_n]
            for t in sorted_tickers:
                if len(selected) >= top_n:
                    break
                if t not in selected:
                    selected.append(t)
            selected_set = set(selected)
            snap_df = pd.concat([
                snap_df[snap_df["ticker"].isin(selected_set)],
                snap_df[~snap_df["ticker"].isin(selected_set)],
            ], ignore_index=True)

        w_map = construct_portfolio_weights(
            snap_df, sub_universe, method=method, top_n=top_n, max_sector_weight=max_sector_weight,
        )
        if not w_map:
            continue

        vol_scale = 1.0
        if target_vol is not None and target_vol > 0:
            asset_rets = pd.DataFrame({
                t: df.loc[:rebal_date, "Close"].pct_change().tail(20)
                for t, df in sub_universe.items() if t in w_map
            }).dropna(how="all").fillna(0.0)
            if len(asset_rets) >= 10:
                w_vec = np.array([w_map.get(c, 0.0) for c in asset_rets.columns], dtype=float)
                port_daily_hist = asset_rets.values @ w_vec
                hist_vol = float(np.std(port_daily_hist) * np.sqrt(252))
                if hist_vol > 0:
                    vol_scale = min(max_leverage, target_vol / hist_vol)

        reg_mult = 1.0
        if regime_scale:
            reg_vals = [
                regime_multipliers.get(str(df.loc[rebal_date, "trend_regime"]), 0.75)
                for df in processed.values()
                if rebal_date in df.index and "trend_regime" in df.columns
            ]
            if reg_vals:
                reg_mult = float(np.mean(reg_vals))

        exposure = max(0.0, min(max_leverage, vol_scale * reg_mult))
        exposures.append(exposure)
        scaled_w = {t: w * exposure for t, w in w_map.items()}

        all_tickers = set(prev_weights) | set(scaled_w) | set(pending_orders)
        desired_orders = {
            t: (scaled_w.get(t, 0.0) - prev_weights.get(t, 0.0)) * float(initial_capital)
            for t in all_tickers
        }
        med_tv_map = {
            t: float(rolling_tv[t].loc[rebal_date]) if t in rolling_tv and rebal_date in rolling_tv[t].index else 0.0
            for t in all_tickers
        }
        cap_res = apply_participation_cap(
            desired_orders,
            med_tv_map,
            max_participation_rate,
            carry_forward=pending_orders,
        )
        pending_orders = dict(cap_res["unfilled_remainder"])
        clipped_trade_count += int(cap_res["clipped_count"])
        latest_participation = dict(cap_res["participation_by_name"])
        latest_days_to_trade = dict(cap_res["days_to_trade"])
        if cap_res["blocked"]:
            liquidity_blocked_reason = cap_res["blocked_reason"]

        if max_participation_rate is not None:
            actual_w = {}
            for t in all_tickers:
                new_w = prev_weights.get(t, 0.0) + float(cap_res["filled_orders"].get(t, 0.0)) / float(initial_capital)
                if abs(new_w) > 1e-9:
                    actual_w[t] = max(0.0, new_w)
            scaled_w = actual_w

        target_sum = sum(scaled_w.values())
        buy_turn = sum(max(0.0, scaled_w.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in all_tickers)
        sell_turn = sum(max(0.0, prev_weights.get(t, 0.0) - scaled_w.get(t, 0.0)) for t in all_tickers)
        turnover = 0.5 * (buy_turn + sell_turn)
        prev_weights = scaled_w
        rebal_cost = (
            estimate_execution_cost(
                buy_turn, adv=0.0, atr_pct=0.0, base_slippage_bps=0.0,
                commission_bps=cost_bps, include_nse_charges=include_nse_charges, side="BUY",
            )
            + estimate_execution_cost(
                sell_turn, adv=0.0, atr_pct=0.0, base_slippage_bps=0.0,
                commission_bps=cost_bps, include_nse_charges=include_nse_charges, side="SELL",
            )
        )

        rebalance_log.append({
            "date": rebal_date.strftime("%Y-%m-%d"),
            "holdings": ", ".join(f"{t.replace('.NS', '')} ({w * 100:.0f}%)" for t, w in scaled_w.items()),
            "exposure_pct": round(exposure * 100.0, 1),
            "turnover_pct": round(turnover * 100.0, 1),
        })

        for day_offset, j in enumerate(range(i, window_end)):
            d0 = ref_dates[j]
            d1 = ref_dates[j + 1]
            day_ret = 0.0
            valid_w = 0.0
            for t, w in scaled_w.items():
                df = processed[t]
                if d0 in df.index and d1 in df.index:
                    if day_offset == 0 and execution_timing == "next_open" and float(df.loc[d1, "Open"]) > 0:
                        r = float(df.loc[d1, "Close"] / df.loc[d1, "Open"] - 1.0)
                    else:
                        r = float(df.loc[d1, "Close"] / df.loc[d0, "Close"] - 1.0)
                    day_ret += w * r
                    valid_w += w
            if valid_w > 0:
                if valid_w < target_sum - 1e-9:
                    day_ret *= target_sum / valid_w
                if day_offset == 0:
                    day_ret -= rebal_cost
                port_returns.append(day_ret)
                port_dates.append(d1)

    if not port_returns:
        return {"error": "No valid trading periods"}

    ret_series = pd.Series(port_returns, index=port_dates, name="Portfolio Returns")
    equity = initial_capital * (1.0 + ret_series).cumprod()
    metrics = compute_metrics(
        equity,
        initial_capital=initial_capital,
        risk_free_rate=risk_free_rate,
        calendar=active_cal,
    )

    if max_participation_rate is None:
        liquidity_mode = "uncapped"
    elif max_participation_rate <= 0:
        liquidity_mode = "blocked"
    else:
        liquidity_mode = "capped"

    return {
        "equity": equity,
        "returns": ret_series,
        "metrics": metrics,
        "rebalance_log": rebalance_log,
        "rebalance_shifts": rebalance_shifts,
        "calendar_warnings": calendar_warnings,
        "calendar_fallback": calendar_fallback,
        "method": method,
        "n_rebalances": len(rebalance_log),
        "avg_turnover_pct": round(float(np.mean([r["turnover_pct"] for r in rebalance_log])), 1),
        "avg_exposure_pct": round(float(np.mean(exposures) * 100.0), 1) if exposures else 100.0,
        "liquidity_mode": liquidity_mode,
        "participation_rate": max_participation_rate,
        "clipped_trade_count": clipped_trade_count,
        "participation_by_name": latest_participation,
        "days_to_trade": latest_days_to_trade,
        "unfilled_remainders": pending_orders,
        "liquidity_blocked_reason": liquidity_blocked_reason,
    }

