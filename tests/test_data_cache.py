# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Offline tests for market data caching and cache key separation."""

import pandas as pd

import quantv2.data.data_layer as data_layer


def _sample_ohlcv(start: str = "2024-01-01", periods: int = 5, base_price: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range(start, periods=periods, freq="B")
    return pd.DataFrame(
        {
            "Open": [base_price + i for i in range(periods)],
            "High": [base_price + 2 + i for i in range(periods)],
            "Low": [base_price - 1 + i for i in range(periods)],
            "Close": [base_price + 1 + i for i in range(periods)],
            "Volume": [1000 + i * 10 for i in range(periods)],
        },
        index=idx,
    )


def test_fetch_data_reuses_cache_and_clears(monkeypatch):
    data_layer.fetch_data.clear()
    calls = []

    def fake_download(ticker, **kwargs):
        calls.append((ticker, kwargs))
        return _sample_ohlcv()

    monkeypatch.setattr(data_layer.yf, "download", fake_download)

    first = data_layer.fetch_data("RELIANCE.NS", period="1y")
    second = data_layer.fetch_data("RELIANCE.NS", period="1y")
    assert len(calls) == 1
    assert first.equals(second)

    data_layer.fetch_data.clear()
    third = data_layer.fetch_data("RELIANCE.NS", period="1y")
    assert len(calls) == 2
    assert third.equals(first)


def test_fetch_data_separates_ranges_intervals_and_adjustment(monkeypatch):
    data_layer.fetch_data.clear()
    calls = []

    def fake_download(ticker, **kwargs):
        calls.append((ticker, kwargs))
        base = 200.0 if kwargs.get("period") == "3y" else 100.0
        return _sample_ohlcv(base_price=base)

    monkeypatch.setattr(data_layer.yf, "download", fake_download)

    p1 = data_layer.fetch_data("TCS.NS", period="1y", interval="1d", auto_adjust=True)
    p3 = data_layer.fetch_data("TCS.NS", period="3y", interval="1d", auto_adjust=True)
    custom = data_layer.fetch_data(
        "TCS.NS",
        period="1y",
        auto_adjust=True,
        start_date="2024-01-01",
        end_date="2024-06-01",
        interval="1d",
    )
    weekly = data_layer.fetch_data("TCS.NS", period="1y", interval="1wk", auto_adjust=True)
    unadj = data_layer.fetch_data("TCS.NS", period="1y", interval="1d", auto_adjust=False)

    assert len(calls) == 5
    assert p1["Close"].iloc[0] != p3["Close"].iloc[0]
    assert not custom.empty and not weekly.empty and not unadj.empty


def test_fetch_data_preserves_empty_and_partial_handling(monkeypatch):
    data_layer.fetch_data.clear()

    monkeypatch.setattr(data_layer.yf, "download", lambda *a, **kw: pd.DataFrame())
    assert data_layer.fetch_data("EMPTY.NS", period="1y").empty

    partial = pd.DataFrame({"Close": [100.0, 101.0]}, index=pd.date_range("2024-01-01", periods=2, freq="B"))
    monkeypatch.setattr(data_layer.yf, "download", lambda *a, **kw: partial)
    assert data_layer.fetch_data("PARTIAL.NS", period="1y").empty
