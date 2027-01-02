# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Offline tests for single-stock trade log CSV export."""

import csv
import io

import pandas as pd

from quantv2.ui.views.helpers import dataframe_to_safe_csv_bytes
from quantv2.ui.views.single_stock import (
    TRADES_CSV_HELP,
    TRADES_EXPORT_COLUMNS,
    build_trades_export_filename,
    prepare_trades_export_df,
)


def test_build_trades_export_filename_with_custom_dates_and_period():
    name_custom = build_trades_export_filename(
        "RELIANCE.NS",
        strategy="ma_20_50",
        start_date="2023-01-01",
        end_date="2024-01-01",
    )
    assert name_custom == "RELIANCE_ma_20_50_2023-01-01_to_2024-01-01_trades.csv"

    name_period = build_trades_export_filename(
        "TCS.NS",
        strategy="single_stock",
        period="5y",
    )
    assert name_period == "TCS_single_stock_5y_trades.csv"


def test_build_trades_export_filename_sanitizes_unsafe_chars():
    name = build_trades_export_filename("../BAD\nTICKER.NS", strategy="ma/20", period="1y")
    assert "/" not in name
    assert "\\" not in name
    assert "\n" not in name
    assert name.endswith("_trades.csv")


def test_prepare_trades_export_df_stable_columns_and_csv_header():
    synthetic_trades = [
        {
            "date": pd.Timestamp("2024-01-05"),
            "type": "BUY",
            "price": 2500.5,
            "shares": 10.0,
            "cost": 12.5,
            "regime": "bull",
            "reason": "SIGNAL",
        },
        {
            "date": pd.Timestamp("2024-01-20"),
            "type": "SELL",
            "price": 2650.0,
            "shares": 10.0,
            "cost": 13.25,
            "pnl_pct": 5.98,
            "hold_days": 15,
            "regime": "bull",
            "reason": "SIGNAL",
        },
    ]
    df = prepare_trades_export_df(synthetic_trades)
    assert list(df.columns) == list(TRADES_EXPORT_COLUMNS)
    assert df["date"].tolist() == ["2024-01-05", "2024-01-20"]

    csv_bytes = dataframe_to_safe_csv_bytes(df, index=False)
    rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8"))))
    assert rows[0] == list(TRADES_EXPORT_COLUMNS)
    assert rows[1][0] == "2024-01-05"
    assert rows[2][1] == "SELL"


def test_prepare_trades_export_df_empty_keeps_stable_header():
    df = prepare_trades_export_df([])
    assert df.empty
    assert list(df.columns) == list(TRADES_EXPORT_COLUMNS)
    for col in TRADES_EXPORT_COLUMNS:
        assert col in TRADES_CSV_HELP
