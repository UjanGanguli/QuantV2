# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Market data fetching and caching utilities powered by Yahoo Finance."""

import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional
from urllib.parse import urlparse

import pandas as pd
import streamlit as st
import yfinance as yf

logger = logging.getLogger(__name__)


def _safe_log_value(value: object) -> str:
    """Return a single line log safe representation without control characters."""
    text = str(value).replace("\r", "?").replace("\n", "?")
    return "".join(ch if ch.isprintable() else "?" for ch in text)

REQUIRED_OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]

NEWS_CATEGORIES: Dict[str, Dict[str, object]] = {
    "India Equities & Indices": {
        "description": "Nifty 50, Sensex, and bellwether NSE large-cap market headlines.",
        "tickers": ["^NSEI", "^BSESN", "RELIANCE.NS", "TCS.NS"],
    },
    "Banking & Financials": {
        "description": "Nifty Bank, RBI policy, lending growth, and financial sector coverage.",
        "tickers": ["^NSEBANK", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "BAJFINANCE.NS"],
    },
    "IT & Technology": {
        "description": "Indian IT services exporters, US tech cycle, and enterprise AI demand.",
        "tickers": ["^CNXIT", "TCS.NS", "INFY.NS", "WIPRO.NS", "^IXIC"],
    },
    "Energy, Metals & Autos": {
        "description": "Energy refining, industrials, EV/auto volumes, and metals cycle.",
        "tickers": ["RELIANCE.NS", "TATASTEEL.NS", "MARUTI.NS", "TATAMOTORS.NS", "LT.NS"],
    },
    "Pharma & Consumer": {
        "description": "Healthcare exports, domestic staples, discretionary consumption, and FMCG.",
        "tickers": ["SUNPHARMA.NS", "HINDUNILVR.NS", "ITC.NS", "TITAN.NS"],
    },
    "Global Markets & Macro": {
        "description": "US equity benchmarks, Treasury yields, Fed commentary, and global risk.",
        "tickers": ["^GSPC", "^DJI", "^IXIC", "^TNX"],
    },
    "Commodities & FX": {
        "description": "Gold, crude oil benchmarks, and USD/INR currency movements.",
        "tickers": ["GC=F", "CL=F", "USDINR=X"],
    },
}

SECTOR_TO_NEWS_CATEGORY: Dict[str, str] = {
    "Financials": "Banking & Financials",
    "IT": "IT & Technology",
    "Energy": "Energy, Metals & Autos",
    "Metals": "Energy, Metals & Autos",
    "Autos": "Energy, Metals & Autos",
    "Industrials": "Energy, Metals & Autos",
    "Pharma": "Pharma & Consumer",
    "FMCG": "Pharma & Consumer",
    "Consumer": "Pharma & Consumer",
    "Telecom": "India Equities & Indices",
}


def _prepare_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep naive dates intact and express aware timestamps as naive UTC."""
    prices = frame[REQUIRED_OHLCV_COLS].dropna().copy()
    if isinstance(prices.index, pd.DatetimeIndex) and prices.index.tz is not None:
        prices.index = prices.index.tz_convert(None)
    return prices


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
        logger.warning("Incomplete OHLCV columns for %s (missing %s)", _safe_log_value(ticker), missing)
        return pd.DataFrame()
    return _prepare_ohlcv(df)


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
        logger.warning("Batch yfinance download failed; falling back to per-ticker fetch: %s", _safe_log_value(exc))
        batch = pd.DataFrame()

    if not batch.empty and isinstance(batch.columns, pd.MultiIndex):
        top_level = set(batch.columns.get_level_values(0))
        for t in tickers:
            if t in top_level:
                try:
                    t_frame = batch[t]
                    if not all(col in t_frame.columns for col in REQUIRED_OHLCV_COLS):
                        logger.warning("Batch frame for %s missing required OHLCV columns; falling back.", _safe_log_value(t))
                        continue
                    sub = _prepare_ohlcv(t_frame)
                    if len(sub) > 100:
                        data[t] = sub
                except Exception as exc:
                    logger.warning("Failed extracting batch OHLCV for %s: %s", _safe_log_value(t), _safe_log_value(exc))

    for t in tickers:
        if t not in data:
            df = fetch_data(t, period, start_date=start_date, end_date=end_date)
            if not df.empty and len(df) > 100:
                data[t] = df
    return data


def _safe_http_url(url: object) -> str:
    if not isinstance(url, str):
        return ""
    parsed = urlparse(url.strip())
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return url.strip()
    return ""


def _parse_publish_time(raw_content: dict, raw_item: dict) -> tuple[float, str]:
    pub_iso = raw_content.get("pubDate") or raw_content.get("displayTime")
    if isinstance(pub_iso, str) and pub_iso.strip():
        try:
            dt = datetime.fromisoformat(pub_iso.strip().replace("Z", "+00:00"))
            dt_utc = dt.astimezone(timezone.utc)
            return dt_utc.timestamp(), dt_utc.strftime("%Y-%m-%d %H:%M UTC")
        except ValueError:
            pass
    pub_epoch = raw_item.get("providerPublishTime")
    if isinstance(pub_epoch, (int, float)) and pub_epoch > 0:
        dt_utc = datetime.fromtimestamp(float(pub_epoch), tz=timezone.utc)
        return float(pub_epoch), dt_utc.strftime("%Y-%m-%d %H:%M UTC")
    return 0.0, "Recent"


def _normalize_news_item(raw_item: dict, source_ticker: str, category: str) -> Optional[dict]:
    """Normalize both yfinance >=0.2.50 nested `content` items and legacy flat dicts."""
    if not isinstance(raw_item, dict):
        return None
    content = raw_item.get("content") if isinstance(raw_item.get("content"), dict) else raw_item
    title = str(content.get("title") or "").strip()
    if not title:
        return None

    provider = content.get("provider")
    if isinstance(provider, dict):
        publisher = str(provider.get("displayName") or "Yahoo Finance").strip()
    else:
        publisher = str(raw_item.get("publisher") or content.get("publisher") or "Yahoo Finance").strip()

    raw_link = (
        (content.get("clickThroughUrl") or {}).get("url")
        if isinstance(content.get("clickThroughUrl"), dict)
        else None
    )
    if not raw_link and isinstance(content.get("canonicalUrl"), dict):
        raw_link = content["canonicalUrl"].get("url")
    if not raw_link:
        raw_link = raw_item.get("link") or content.get("link")

    summary = str(content.get("summary") or content.get("description") or "").strip()
    pub_ts, pub_str = _parse_publish_time(content, raw_item)

    return {
        "title": title,
        "summary": summary,
        "publisher": publisher or "Yahoo Finance",
        "link": _safe_http_url(raw_link),
        "published_ts": pub_ts,
        "published_at": pub_str,
        "source_ticker": source_ticker,
        "category": category,
    }


@st.cache_data(ttl=600, show_spinner=False)
def fetch_ticker_news(ticker: str, category: str = "Stock News", max_items: int = 8) -> List[dict]:
    """Fetch and normalize Yahoo Finance news items for a single ticker."""
    if not ticker:
        return []
    try:
        raw_news = yf.Ticker(ticker).news or []
    except Exception as exc:
        logger.warning("Failed fetching news for %s: %s", _safe_log_value(ticker), _safe_log_value(exc))
        return []

    items: List[dict] = []
    for raw_item in raw_news:
        norm = _normalize_news_item(raw_item, source_ticker=ticker, category=category)
        if norm is not None:
            items.append(norm)
        if len(items) >= max_items:
            break
    items.sort(key=lambda x: x["published_ts"], reverse=True)
    return items


@st.cache_data(ttl=600, show_spinner=False)
def fetch_category_news(category: str = "All Categories", limit: int = 20) -> List[dict]:
    """Fetch deduplicated market news for one category or across all categories."""
    if category == "All Categories":
        cat_items = list(NEWS_CATEGORIES.items())
        per_ticker = 4
    elif category in NEWS_CATEGORIES:
        cat_items = [(category, NEWS_CATEGORIES[category])]
        per_ticker = 8
    else:
        return []

    collected: List[dict] = []
    seen = set()
    for cat_name, cfg in cat_items:
        tickers = cfg.get("tickers", [])
        if not isinstance(tickers, list):
            continue
        for t in tickers:
            for item in fetch_ticker_news(str(t), category=cat_name, max_items=per_ticker):
                dedup_key = item["link"] or item["title"].lower()
                if dedup_key not in seen:
                    seen.add(dedup_key)
                    collected.append(item)

    collected.sort(key=lambda x: x["published_ts"], reverse=True)
    return collected[:limit]
