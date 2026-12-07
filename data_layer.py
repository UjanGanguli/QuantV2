"""Market data fetching and caching utilities powered by Yahoo Finance."""

import logging
from typing import Dict, Optional

import pandas as pd
import streamlit as st
import yfinance as yf

logger = logging.getLogger(__name__)

REQUIRED_OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


@st.cache_data(ttl=900, show_spinner=False)
def fetch_data(
    ticker: str,
    period: str = "5y",
    auto_adjust: bool = True,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance with corporate-action adjustment."""
    dl_kwargs = dict(interval="1d", auto_adjust=auto_adjust, progress=False)
    if start_date and end_date:
        dl_kwargs["start"] = start_date
        dl_kwargs["end"] = end_date
    else:
        dl_kwargs["period"] = period

    df = yf.download(ticker, **dl_kwargs)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    missing = [c for c in REQUIRED_OHLCV_COLS if c not in df.columns]
    if missing:
        logger.warning("Incomplete OHLCV columns for %s (missing %s)", ticker, missing)
        return pd.DataFrame()
    df = df[REQUIRED_OHLCV_COLS].dropna().copy()
    return df


@st.cache_data(ttl=900, show_spinner=False)
def fetch_multi(
    tickers: list,
    period: str = "5y",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """Fetch OHLCV data for multiple tickers in a concurrent batch with per-ticker fallback."""
    data: Dict[str, pd.DataFrame] = {}
    if not tickers:
        return data

    dl_kwargs = dict(interval="1d", group_by="ticker", auto_adjust=True, threads=True, progress=False)
    if start_date and end_date:
        dl_kwargs["start"] = start_date
        dl_kwargs["end"] = end_date
    else:
        dl_kwargs["period"] = period

    try:
        batch = yf.download(tickers, **dl_kwargs)
    except Exception as exc:
        logger.warning("Batch yfinance download failed; falling back to per-ticker fetch: %s", exc)
        batch = pd.DataFrame()

    if not batch.empty and isinstance(batch.columns, pd.MultiIndex):
        top_level = set(batch.columns.get_level_values(0))
        for t in tickers:
            if t in top_level:
                try:
                    t_frame = batch[t]
                    if not all(col in t_frame.columns for col in REQUIRED_OHLCV_COLS):
                        logger.warning("Batch frame for %s missing required OHLCV columns; falling back.", t)
                        continue
                    sub = t_frame[REQUIRED_OHLCV_COLS].dropna().copy()
                    if len(sub) > 100:
                        data[t] = sub
                except Exception as exc:
                    logger.warning("Failed extracting batch OHLCV for %s: %s", t, exc)

    for t in tickers:
        if t not in data:
            df = fetch_data(t, period, start_date=start_date, end_date=end_date)
            if not df.empty and len(df) > 100:
                data[t] = df
    return data
