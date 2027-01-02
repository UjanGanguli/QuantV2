# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Offline tests for shared cache isolation, size bounds, and copy-safety."""

import ast
from pathlib import Path

import pandas as pd

import data_layer


def _sample_ohlcv(periods: int = 5, base_price: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=periods, freq="B")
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


def test_all_streamlit_caches_have_ttl_and_max_entries():
    repo_root = Path(__file__).resolve().parent.parent
    py_files = [
        p
        for p in repo_root.rglob("*.py")
        if ".venv" not in p.parts and "tests" not in p.parts
    ]
    checked = 0
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                func = dec.func
                is_cache = (
                    isinstance(func, ast.Attribute)
                    and func.attr in {"cache_data", "cache_resource"}
                )
                if not is_cache:
                    continue
                checked += 1
                kw_map = {kw.arg: kw.value for kw in dec.keywords if kw.arg}
                assert "ttl" in kw_map, f"Missing ttl on {path.name}:{node.name}"
                assert "max_entries" in kw_map, f"Missing max_entries on {path.name}:{node.name}"
    assert checked >= 4


def test_cache_keys_isolate_symbol_range_interval_provider_and_schema(monkeypatch):
    data_layer.fetch_data.clear()
    calls = []

    def fake_download(ticker, **kwargs):
        calls.append((ticker, kwargs))
        return _sample_ohlcv()

    monkeypatch.setattr(data_layer.yf, "download", fake_download)

    data_layer.fetch_data("INFY.NS", period="1y", interval="1d", provider="yfinance", schema_version="v1")
    data_layer.fetch_data("TCS.NS", period="1y", interval="1d", provider="yfinance", schema_version="v1")
    data_layer.fetch_data("INFY.NS", period="3y", interval="1d", provider="yfinance", schema_version="v1")
    data_layer.fetch_data("INFY.NS", period="1y", interval="1wk", provider="yfinance", schema_version="v1")
    data_layer.fetch_data("INFY.NS", period="1y", interval="1d", provider="alt", schema_version="v1")
    data_layer.fetch_data("INFY.NS", period="1y", interval="1d", provider="yfinance", schema_version="v2")

    assert len(calls) == 6


def test_mutating_returned_data_does_not_corrupt_cached_reads(monkeypatch):
    data_layer.fetch_data.clear()
    data_layer.fetch_ticker_news.clear()

    monkeypatch.setattr(data_layer.yf, "download", lambda *a, **kw: _sample_ohlcv(base_price=150.0))

    df1 = data_layer.fetch_data("HDFCBANK.NS", period="1y")
    original_close = float(df1["Close"].iloc[0])
    df1["Close"] = -999.0

    df2 = data_layer.fetch_data("HDFCBANK.NS", period="1y")
    assert float(df2["Close"].iloc[0]) == original_close

    class FakeTicker:
        news = [
            {
                "title": "Sample Headline",
                "publisher": "Wire",
                "link": "https://example.com/news",
                "providerPublishTime": 1700000000,
            }
        ]

    monkeypatch.setattr(data_layer.yf, "Ticker", lambda _t: FakeTicker())
    news1 = data_layer.fetch_ticker_news("HDFCBANK.NS")
    news1[0]["title"] = "MUTATED"
    news1.append({"title": "INJECTED"})

    news2 = data_layer.fetch_ticker_news("HDFCBANK.NS")
    assert len(news2) == 1
    assert news2[0]["title"] == "Sample Headline"
