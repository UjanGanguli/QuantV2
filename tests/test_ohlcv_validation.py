# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
"""Offline tests for OHLCV bar validation across data_layer and dashboard views."""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quantv2.data import data_layer
from quantv2.ui.views import cross_sectional, single_stock
from tests.test_quant_engine import make_synthetic_ohlcv


def _make_small_bars(n: int = 5, start: str = "2026-01-05") -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n)
    return pd.DataFrame(
        {
            "Open": [100.0 + i for i in range(n)],
            "High": [105.0 + i for i in range(n)],
            "Low": [95.0 + i for i in range(n)],
            "Close": [102.0 + i for i in range(n)],
            "Volume": [1000.0 + i * 10 for i in range(n)],
        },
        index=dates,
    )


def _single_stock_params(ticker: str = "RELIANCE.NS") -> dict:
    return {
        "selected_ticker": ticker,
        "period": "1y",
        "start_date": None,
        "end_date": None,
        "ma_fast": 20,
        "ma_slow": 50,
        "wt_mom": 1.0,
        "wt_mr": 1.0,
        "wt_vol": 1.0,
        "use_vol_sizing": True,
        "target_vol": 0.15,
        "max_position": 1.0,
        "regime_aware": True,
        "quality_filter": True,
        "initial_capital": 100_000.0,
        "slippage": 5,
        "commission": 3,
        "execution_timing": "next_open",
        "include_nse_charges": False,
        "integer_shares": False,
        "risk_free_rate": 0.06,
        "use_wilder_rsi": True,
        "check_intraday_stops": True,
        "atr_stop_mult": 2.5,
        "trailing_stop_pct": 0.0,
        "min_hold_days": 1,
        "max_hold_days": 0,
        "exit_mc_threshold": 0.35,
        "rsi_exit": 75,
        "mc_exit_horizon": 20,
        "mc_exit_sims": 50,
        "lookback": 60,
        "random_seed": 42,
    }


def _cross_sectional_params(tickers: list[str]) -> dict:
    return {
        "cs_universe_tickers": tickers,
        "period": "1y",
        "start_date": None,
        "end_date": None,
        "top_n": 2,
        "port_method": "equal_weight",
        "max_sector_pct": 1.0,
        "rank_buffer": 0,
        "run_long_short": False,
        "bottom_n": 2,
        "rebal_freq": 20,
        "short_borrow_bps": 100.0,
        "run_ic": False,
        "cs_regime_scale": False,
        "use_vol_sizing": False,
        "target_vol": 0.15,
        "max_position": 1.0,
        "ma_fast": 10,
        "ma_slow": 30,
        "wt_mom": 1.0,
        "wt_mr": 1.0,
        "wt_vol": 1.0,
        "regime_aware": True,
        "quality_filter": True,
        "initial_capital": 100_000.0,
        "slippage": 5,
        "commission": 3,
        "execution_timing": "next_open",
        "include_nse_charges": False,
        "risk_free_rate": 0.06,
        "use_wilder_rsi": True,
    }


def test_validate_ohlcv_bars_accepts_valid_data():
    assert data_layer.validate_ohlcv_bars(make_synthetic_ohlcv(n_days=120), "TCS.NS") is None

    flat_zero_vol = _make_small_bars(n=3)
    flat_zero_vol[["Open", "High", "Low", "Close"]] = 150.0
    flat_zero_vol["Volume"] = 0.0
    assert data_layer.validate_ohlcv_bars(flat_zero_vol, "INFY.NS") is None

    intraday = _make_small_bars(n=3)
    intraday.index = pd.to_datetime(["2026-01-05 09:15:00", "2026-01-05 09:30:00", "2026-01-05 09:45:00"])
    assert data_layer.validate_ohlcv_bars(intraday, "TCS.NS") is None


def test_validate_ohlcv_bars_rejects_empty_missing_and_duplicate_cols():
    empty_err = data_layer.validate_ohlcv_bars(pd.DataFrame(), "EMPTY.NS")
    assert empty_err is not None and "EMPTY.NS" in empty_err and "no bar data" in empty_err

    missing_err = data_layer.validate_ohlcv_bars(_make_small_bars()[["Open", "Close"]], "MISS.NS")
    assert missing_err is not None and "MISS.NS" in missing_err
    assert "High" in missing_err and "Low" in missing_err and "Volume" in missing_err

    dup_cols_df = _make_small_bars()
    dup_cols_df = pd.concat([dup_cols_df, dup_cols_df["Close"].rename("Close")], axis=1)
    dup_err = data_layer.validate_ohlcv_bars(dup_cols_df, "DUPCOL.NS")
    assert dup_err is not None and "DUPCOL.NS" in dup_err and "duplicate columns" in dup_err


def test_validate_ohlcv_bars_rejects_bad_timestamps():
    non_dt = _make_small_bars()
    non_dt.index = pd.Index(["not-a-date", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"])
    non_dt_err = data_layer.validate_ohlcv_bars(non_dt, "IDX.NS")
    assert non_dt_err is not None and "IDX.NS" in non_dt_err and "DatetimeIndex" in non_dt_err

    nat_df = _make_small_bars()
    nat_df.index = pd.DatetimeIndex(["2026-01-05", pd.NaT, "2026-01-07", "2026-01-08", "2026-01-09"])
    nat_err = data_layer.validate_ohlcv_bars(nat_df, "NAT.NS")
    assert nat_err is not None and "NAT.NS" in nat_err and "NaT" in nat_err and "row 1" in nat_err

    dup_ts = _make_small_bars()
    dup_ts.index = pd.DatetimeIndex(["2026-01-05", "2026-01-06", "2026-01-06", "2026-01-08", "2026-01-09"])
    dup_ts_err = data_layer.validate_ohlcv_bars(dup_ts, "DUPTS.NS")
    assert dup_ts_err is not None and "DUPTS.NS" in dup_ts_err
    assert "duplicate timestamp" in dup_ts_err and "2026-01-06" in dup_ts_err

    ooo_df = _make_small_bars()
    ooo_df.index = pd.DatetimeIndex(["2026-01-05", "2026-01-07", "2026-01-06", "2026-01-08", "2026-01-09"])
    ooo_err = data_layer.validate_ohlcv_bars(ooo_df, "OOO.NS")
    assert ooo_err is not None and "OOO.NS" in ooo_err
    assert "out-of-order timestamp" in ooo_err and "2026-01-06" in ooo_err


@pytest.mark.parametrize(
    "col,bad_val",
    [
        ("Close", np.nan),
        ("High", np.inf),
        ("Low", -np.inf),
        ("Open", "bad-number"),
    ],
)
def test_validate_ohlcv_bars_rejects_non_numeric_and_non_finite(col, bad_val):
    df = _make_small_bars()
    df[col] = df[col].astype(object)
    df.iloc[2, df.columns.get_loc(col)] = bad_val
    err = data_layer.validate_ohlcv_bars(df, "FIN.NS")
    assert err is not None
    assert "FIN.NS" in err
    assert col in err
    assert "2026-01-07" in err


def test_validate_ohlcv_bars_rejects_price_volume_and_envelope_rules():
    neg_open = _make_small_bars()
    neg_open.iloc[1, neg_open.columns.get_loc("Open")] = -1.0
    err = data_layer.validate_ohlcv_bars(neg_open, "NEGOPEN.NS")
    assert err is not None and "NEGOPEN.NS" in err and "negative price in Open" in err and "2026-01-06" in err

    neg_close = _make_small_bars()
    neg_close.iloc[2, neg_close.columns.get_loc("Close")] = -5.0
    err = data_layer.validate_ohlcv_bars(neg_close, "NEGCLOSE.NS")
    assert err is not None and "NEGCLOSE.NS" in err and "negative price in Close" in err and "2026-01-07" in err

    zero_close = _make_small_bars()
    zero_close.iloc[3, zero_close.columns.get_loc("Close")] = 0.0
    err = data_layer.validate_ohlcv_bars(zero_close, "ZERO.NS")
    assert err is not None and "ZERO.NS" in err and "non-positive price in Close" in err and "2026-01-08" in err

    neg_vol = _make_small_bars()
    neg_vol.iloc[1, neg_vol.columns.get_loc("Volume")] = -10.0
    err = data_layer.validate_ohlcv_bars(neg_vol, "NEGVOL.NS")
    assert err is not None and "NEGVOL.NS" in err and "negative volume" in err and "2026-01-06" in err

    high_below_open = _make_small_bars()
    high_below_open.iloc[1, high_below_open.columns.get_loc("Open")] = 110.0
    err = data_layer.validate_ohlcv_bars(high_below_open, "HBO.NS")
    assert err is not None and "HBO.NS" in err and "high is below" in err and "2026-01-06" in err

    high_below_close = _make_small_bars()
    high_below_close.iloc[2, high_below_close.columns.get_loc("Close")] = 112.0
    err = data_layer.validate_ohlcv_bars(high_below_close, "HBC.NS")
    assert err is not None and "HBC.NS" in err and "high is below" in err and "2026-01-07" in err

    high_below_low = _make_small_bars()
    high_below_low.iloc[3, high_below_low.columns.get_loc("High")] = 90.0
    high_below_low.iloc[3, high_below_low.columns.get_loc("Open")] = 88.0
    high_below_low.iloc[3, high_below_low.columns.get_loc("Close")] = 89.0
    err = data_layer.validate_ohlcv_bars(high_below_low, "HBL.NS")
    assert err is not None and "HBL.NS" in err and "high is below" in err and "2026-01-08" in err

    low_above_open = _make_small_bars()
    low_above_open.iloc[1, low_above_open.columns.get_loc("Open")] = 90.0
    err = data_layer.validate_ohlcv_bars(low_above_open, "LAO.NS")
    assert err is not None and "LAO.NS" in err and "low is above" in err and "2026-01-06" in err

    low_above_close = _make_small_bars()
    low_above_close.iloc[2, low_above_close.columns.get_loc("Close")] = 91.0
    err = data_layer.validate_ohlcv_bars(low_above_close, "LAC.NS")
    assert err is not None and "LAC.NS" in err and "low is above" in err and "2026-01-07" in err

    low_above_high = _make_small_bars()
    low_above_high.iloc[4, low_above_high.columns.get_loc("Low")] = 120.0
    low_above_high.iloc[4, low_above_high.columns.get_loc("Open")] = 121.0
    low_above_high.iloc[4, low_above_high.columns.get_loc("Close")] = 122.0
    err = data_layer.validate_ohlcv_bars(low_above_high, "LAH.NS")
    assert (
        err is not None
        and "LAH.NS" in err
        and "2026-01-09" in err
        and ("low is above" in err or "high is below" in err)
    )


def test_validate_ohlcv_bars_sanitizes_control_chars_in_ticker():
    bad_df = _make_small_bars()
    bad_df.iloc[0, bad_df.columns.get_loc("Volume")] = -1.0
    err = data_layer.validate_ohlcv_bars(bad_df, "BAD\r\n\x1b[31m")
    assert err is not None
    assert "\r" not in err and "\n" not in err and "\x1b" not in err
    assert "BAD" in err and "2026-01-05" in err


def test_fetch_data_validates_caches_and_rejects_dup_multiindex():
    data_layer.fetch_data.clear()
    corrupt = make_synthetic_ohlcv(n_days=120, seed=7)
    bad_date = corrupt.index[5].strftime("%Y-%m-%d")
    corrupt.iloc[5, corrupt.columns.get_loc("Volume")] = -100.0

    with patch.object(data_layer.yf, "download", return_value=corrupt) as mock_dl:
        first = data_layer.fetch_data("BAD.NS", period="1y")
        second = data_layer.fetch_data("BAD.NS", period="1y")
        assert mock_dl.call_count == 1
        assert first.empty and second.empty
        assert "BAD.NS" in first.attrs.get("validation_error", "")
        assert bad_date in first.attrs.get("validation_error", "")
        assert second.attrs.get("validation_error") == first.attrs.get("validation_error")

    data_layer.fetch_data.clear()
    valid = make_synthetic_ohlcv(n_days=120, seed=8)
    multi_valid = pd.DataFrame(
        valid.values,
        index=valid.index,
        columns=pd.MultiIndex.from_product([valid.columns, ["GOOD.NS"]]),
    )
    with patch.object(data_layer.yf, "download", return_value=multi_valid):
        out = data_layer.fetch_data("GOOD.NS", period="1y")
        assert len(out) == 120
        assert list(out.columns) == data_layer.REQUIRED_OHLCV_COLS

    data_layer.fetch_data.clear()
    multi_dup = pd.concat([multi_valid, multi_valid], axis=1)
    with patch.object(data_layer.yf, "download", return_value=multi_dup):
        dup_out = data_layer.fetch_data("DUP.NS", period="1y")
        assert dup_out.empty
        assert "duplicate columns" in dup_out.attrs.get("validation_error", "")


def test_fetch_multi_omits_corrupt_ticker_and_records_issue():
    data_layer.fetch_multi.clear()
    data_layer.fetch_data.clear()
    good_tcs = make_synthetic_ohlcv(n_days=130, seed=11)
    bad_infy = make_synthetic_ohlcv(n_days=130, seed=12)
    bad_date = bad_infy.index[3].strftime("%Y-%m-%d")
    bad_infy.iloc[3, bad_infy.columns.get_loc("Close")] = -10.0

    batch = pd.concat({"TCS.NS": good_tcs, "INFY.NS": bad_infy}, axis=1)
    with patch.object(data_layer.yf, "download", return_value=batch):
        data, issues = data_layer.fetch_multi_with_issues(["TCS.NS", "INFY.NS"], period="1y")
        assert list(data.keys()) == ["TCS.NS"]
        assert "INFY.NS" in issues
        assert "INFY.NS" in issues["INFY.NS"] and bad_date in issues["INFY.NS"]

        only_data = data_layer.fetch_multi(["TCS.NS", "INFY.NS"], period="1y")
        assert list(only_data.keys()) == ["TCS.NS"]


def test_single_stock_view_stops_before_features_on_invalid_data():
    empty_err = pd.DataFrame()
    empty_err.attrs["validation_error"] = "Invalid OHLCV data for RELIANCE.NS: negative volume on 2026-01-06."

    with (
        patch.object(single_stock, "st") as mock_st,
        patch.object(single_stock, "fetch_data", return_value=empty_err),
        patch.object(single_stock, "compute_features") as mock_features,
        patch.object(single_stock, "run_backtest") as mock_bt,
    ):
        mock_st.spinner.return_value = nullcontext()
        ok = single_stock.handle_single_stock_mode(
            _single_stock_params("RELIANCE.NS"),
            run_btn=True,
            run_wf=False,
            wf_folds=3,
            run_sig_test=False,
            benchmark_choice="Buy & Hold (Stock)",
            slippage=5,
            commission=3,
            random_seed=42,
        )
        assert ok is False
        mock_features.assert_not_called()
        mock_bt.assert_not_called()
        mock_st.warning.assert_called_once_with(empty_err.attrs["validation_error"])

    bad_raw = make_synthetic_ohlcv(n_days=120, seed=19)
    bad_date = bad_raw.index[4].strftime("%Y-%m-%d")
    bad_raw.iloc[4, bad_raw.columns.get_loc("Volume")] = -5.0

    with (
        patch.object(single_stock, "st") as mock_st,
        patch.object(single_stock, "fetch_data", return_value=bad_raw),
        patch.object(single_stock, "compute_features") as mock_features,
        patch.object(single_stock, "run_backtest") as mock_bt,
    ):
        mock_st.spinner.return_value = nullcontext()
        ok = single_stock.handle_single_stock_mode(
            _single_stock_params("RELIANCE.NS"),
            run_btn=True,
            run_wf=False,
            wf_folds=3,
            run_sig_test=False,
            benchmark_choice="Buy & Hold (Stock)",
            slippage=5,
            commission=3,
            random_seed=42,
        )
        assert ok is False
        mock_features.assert_not_called()
        mock_bt.assert_not_called()
        warn_msg = mock_st.warning.call_args.args[0]
        assert "RELIANCE.NS" in warn_msg and bad_date in warn_msg


def test_cross_sectional_view_skips_invalid_ticker_and_continues():
    data_layer.fetch_multi.clear()
    data_layer.fetch_data.clear()
    good_a = make_synthetic_ohlcv(n_days=220, drift=0.0005, seed=21)
    good_b = make_synthetic_ohlcv(n_days=220, drift=0.0002, seed=22)
    bad_c = make_synthetic_ohlcv(n_days=220, drift=0.0003, seed=23)
    bad_date = bad_c.index[2].strftime("%Y-%m-%d")
    bad_c.iloc[2, bad_c.columns.get_loc("High")] = 1.0

    batch = pd.concat({"TCS.NS": good_a, "INFY.NS": good_b, "WIPRO.NS": bad_c}, axis=1)
    seen_universe_keys: list[str] = []
    real_preprocess = cross_sectional.preprocess_universe

    def spy_preprocess(universe_data, *args, **kwargs):
        seen_universe_keys.extend(sorted(universe_data.keys()))
        return real_preprocess(universe_data, *args, **kwargs)

    fake_state: dict = {}
    with (
        patch.object(cross_sectional, "st") as mock_st,
        patch.object(data_layer.yf, "download", return_value=batch),
        patch.object(cross_sectional, "preprocess_universe", side_effect=spy_preprocess),
        patch.object(cross_sectional, "_render_cross_sectional_results") as mock_render,
    ):
        mock_st.spinner.return_value = nullcontext()
        mock_st.session_state = fake_state
        ok = cross_sectional.handle_cross_sectional_mode(
            _cross_sectional_params(["TCS.NS", "INFY.NS", "WIPRO.NS"]),
            run_btn=True,
            initial_capital=100_000.0,
            risk_free_rate=0.06,
            period="1y",
        )

    assert ok is True
    assert seen_universe_keys == ["INFY.NS", "TCS.NS"]
    assert sorted(fake_state["results_cs_v2"]["universe_data"].keys()) == ["INFY.NS", "TCS.NS"]
    assert fake_state["results_cs_v2"]["skipped_tickers"] == []
    mock_render.assert_called_once()
    warnings = [call.args[0] for call in mock_st.warning.call_args_list if call.args]
    assert any("WIPRO.NS" in msg and bad_date in msg for msg in warnings)
