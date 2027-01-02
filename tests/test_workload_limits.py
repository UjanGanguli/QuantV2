# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Offline boundary tests for analysis workload safety limits."""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

import quantv2.data.data_layer as data_layer
from quantv2.core.quant_engine import BacktestConfig, run_backtest, run_portfolio_backtest
from quantv2.core.workload_limits import (
    DEFAULT_WORKLOAD_LIMITS,
    WorkloadLimitError,
    get_workload_limits,
    validate_date_range,
    validate_preset_workload,
    validate_series_rows,
    validate_ticker_count,
)
from tests.test_quant_engine import make_synthetic_ohlcv


def test_ticker_count_boundary_at_and_over_limit():
    limit = DEFAULT_WORKLOAD_LIMITS.max_tickers_per_request
    at_limit = [f"SYM{i}.NS" for i in range(limit)]
    over_limit = [f"SYM{i}.NS" for i in range(limit + 1)]

    assert len(validate_ticker_count(at_limit)) == limit
    with pytest.raises(WorkloadLimitError, match=str(limit)):
        validate_ticker_count(over_limit)


def test_date_range_boundary_at_and_over_limit():
    limit = DEFAULT_WORKLOAD_LIMITS.max_date_range_days
    start = pd.Timestamp("2015-01-01").date()
    at_limit_end = (pd.Timestamp(start) + pd.Timedelta(days=limit)).date()
    over_limit_end = (pd.Timestamp(start) + pd.Timedelta(days=limit + 1)).date()

    validate_date_range(start, at_limit_end)
    with pytest.raises(WorkloadLimitError, match=str(limit)):
        validate_date_range(start, over_limit_end)


def test_series_rows_boundary_at_and_over_limit():
    limit = DEFAULT_WORKLOAD_LIMITS.max_series_rows
    validate_series_rows(limit, ticker="TCS.NS")
    with pytest.raises(WorkloadLimitError, match=str(limit)):
        validate_series_rows(limit + 1, ticker="TCS.NS")


def test_env_overrides_update_limits(monkeypatch):
    monkeypatch.setenv("QUANTV2_MAX_TICKERS", "7")
    monkeypatch.setenv("QUANTV2_MAX_DATE_RANGE_DAYS", "365")
    monkeypatch.setenv("QUANTV2_MAX_SERIES_ROWS", "500")
    limits = get_workload_limits()
    assert limits.max_tickers_per_request == 7
    assert limits.max_date_range_days == 365
    assert limits.max_series_rows == 500


def test_data_layer_rejects_over_limit_before_fetching():
    data_layer.fetch_data.clear()
    data_layer.fetch_multi.clear()

    with patch.object(data_layer.yf, "download") as mock_dl:
        df = data_layer.fetch_data(
            "RELIANCE.NS",
            start_date="2010-01-01",
            end_date="2025-01-01",
        )
        assert df.empty
        assert "exceeding the maximum" in df.attrs.get("validation_error", "")
        mock_dl.assert_not_called()

        over_tickers = [f"T{i}.NS" for i in range(DEFAULT_WORKLOAD_LIMITS.max_tickers_per_request + 1)]
        with pytest.raises(WorkloadLimitError, match="Too many symbols"):
            data_layer.fetch_multi(over_tickers)
        mock_dl.assert_not_called()


def test_quant_engine_rejects_over_limit_rows_and_tickers(monkeypatch):
    monkeypatch.setenv("QUANTV2_MAX_SERIES_ROWS", "120")
    df = make_synthetic_ohlcv(n_days=130)
    with pytest.raises(WorkloadLimitError, match="120"):
        run_backtest(df, BacktestConfig())

    monkeypatch.setenv("QUANTV2_MAX_TICKERS", "2")
    universe = {f"S{i}.NS": make_synthetic_ohlcv(n_days=110) for i in range(3)}
    with pytest.raises(WorkloadLimitError, match="2"):
        run_portfolio_backtest(universe)


def test_preset_workload_validation_rejects_oversized_preset():
    limit = DEFAULT_WORKLOAD_LIMITS.max_preset_tickers
    oversized = {
        "cs_universe_tickers": [f"S{i}.NS" for i in range(limit + 1)],
        "start_date": "2020-01-01",
        "end_date": "2025-01-01",
    }
    with pytest.raises(WorkloadLimitError, match=str(limit)):
        validate_preset_workload(oversized)
