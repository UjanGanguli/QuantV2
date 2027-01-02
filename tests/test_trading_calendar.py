# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Offline tests for exchange trading calendar and session-aware backtest dates."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from quantv2.core.quant_engine import (
    BacktestConfig,
    compute_features,
    compute_metrics,
    detect_regime,
    generate_signals,
    run_backtest,
    run_portfolio_backtest,
)
from quantv2.data.trading_calendar import (
    NSE_CALENDAR,
    ExchangeCalendar,
    audit_price_dates,
    count_trading_sessions,
    resolve_rebalance_date,
    sessions_per_year_for_range,
)
from tests.test_quant_engine import make_synthetic_ohlcv


def test_rebalance_on_holiday_shifts_to_next_valid_session():
    # 2024-01-26 is Republic Day (Friday, NSE holiday); next session is Monday 2024-01-29
    available = pd.bdate_range("2024-01-22", "2024-02-02").date
    available = [d for d in available if d != date(2024, 1, 26)]

    res = resolve_rebalance_date(date(2024, 1, 26), available_dates=available, calendar=NSE_CALENDAR)
    assert res.shifted is True
    assert res.shift_reason == "holiday"
    assert res.resolved_date == date(2024, 1, 29)
    assert res.used_fallback is False


def test_special_weekend_session_is_tradable():
    # 2024-05-18 is a Saturday special live trading session on NSE
    special_sat = date(2024, 5, 18)
    assert NSE_CALENDAR.is_trading_session(special_sat) is True
    res = resolve_rebalance_date(special_sat, calendar=NSE_CALENDAR)
    assert res.shifted is False
    assert res.resolved_date == special_sat


def test_annualization_uses_session_count_for_selected_range():
    # Build a calendar with 200 sessions/year vs 252
    custom_cal = ExchangeCalendar(
        exchange="TEST",
        source="Fixture",
        year_coverage=(2024, 2024),
        holidays=frozenset(d.date() for d in pd.bdate_range("2024-01-01", "2024-12-31")[::5]),
    )
    dates = pd.bdate_range("2024-01-01", "2024-12-31")
    ann_sessions, fallback = sessions_per_year_for_range(dates, calendar=custom_cal)
    assert fallback is False
    assert ann_sessions < 220.0

    # Constant positive return series: different session count changes annualized vol / CAGR
    rets = np.full(len(dates), 0.001)
    rets[::2] = 0.002
    equity = pd.Series(100000.0 * np.cumprod(1.0 + rets), index=dates)
    m_default = compute_metrics(equity)
    m_cal = compute_metrics(equity, calendar=custom_cal)
    assert m_cal["Ann. Volatility (%)"] != m_default["Ann. Volatility (%)"]


def test_missing_calendar_coverage_warns_and_falls_back_without_blocking():
    narrow_cal = ExchangeCalendar(
        exchange="NSE",
        source="Limited Fixture",
        year_coverage=(2024, 2024),
    )
    # 2022 dates are outside narrow_cal coverage
    df = make_synthetic_ohlcv(n_days=140, seed=7)
    df.index = pd.bdate_range("2022-01-03", periods=len(df))
    audit = audit_price_dates(df.index, calendar=narrow_cal)
    assert audit.used_fallback is True
    assert 2022 in audit.missing_coverage_years
    assert any("falling back to dates present in the price data" in w for w in audit.warnings)

    # Backtest still runs cleanly and surfaces warnings
    feat = generate_signals(detect_regime(compute_features(df)))
    res = run_backtest(feat, BacktestConfig(calendar=narrow_cal, mc_exit_sims=20))
    assert not res["equity"].empty
    assert res["calendar_fallback"] is True
    assert len(res["calendar_warnings"]) >= 1


def test_audit_flags_holiday_rows_and_missing_sessions():
    # Include 2024-01-26 (holiday) and drop 2024-01-29 (valid session)
    dates = pd.DatetimeIndex(
        [
            "2024-01-24",
            "2024-01-25",
            "2024-01-26",
            "2024-01-30",
        ]
    )
    audit = audit_price_dates(dates, calendar=NSE_CALENDAR)
    assert date(2024, 1, 26) in audit.holiday_rows
    assert date(2024, 1, 29) in audit.missing_sessions
    assert len(audit.warnings) == 2


def test_count_trading_sessions_and_portfolio_rebalance_shifts():
    # Count sessions between 2024-01-25 and 2024-01-30 (excludes 26th holiday and weekend)
    sessions, fallback = count_trading_sessions(date(2024, 1, 25), date(2024, 1, 30), calendar=NSE_CALENDAR)
    assert fallback is False
    assert sessions == 2  # Jan 29, Jan 30

    # Portfolio backtest with a scheduled rebalance on 2024-01-26 (holiday)
    dates = pd.bdate_range("2023-06-01", periods=220)
    dates = dates[dates != pd.Timestamp("2024-01-26")]
    universe = {}
    for idx, sym in enumerate(["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]):
        raw = make_synthetic_ohlcv(n_days=len(dates), seed=10 + idx)
        raw.index = dates
        universe[sym] = raw

    bt = run_portfolio_backtest(
        universe,
        top_n=2,
        calendar=NSE_CALENDAR,
        scheduled_rebalance_dates=[date(2023, 12, 1), date(2024, 1, 26)],
    )
    assert "error" not in bt
    assert any(s["requested"] == "2024-01-26" and s["resolved"] == "2024-01-29" for s in bt["rebalance_shifts"])
