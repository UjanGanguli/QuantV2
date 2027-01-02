# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Market data fetching and caching utilities powered by Yahoo Finance.

Shared Cache Isolation Policy:
    All `@st.cache_data` / `@st.cache_resource` caches in this module are shared
    across user sessions and MUST:
    - Declare explicit `ttl` and `max_entries` bounds.
    - Key on every input that affects output (ticker/symbol, range, interval,
      adjustment, provider, and `CACHE_SCHEMA_VERSION`).
    - Never store secrets, `st.session_state`, uploaded files, or per-user data.
    - Return copy-safe values so caller mutations cannot poison cached entries.
"""

import math
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st
import yfinance as yf

from quantv2.data.url_safety import safe_external_url
from quantv2.core.log_safety import get_safe_logger
from quantv2.core.log_safety import safe_log_value as _safe_log_value
from quantv2.data.url_safety import safe_external_url
from quantv2.data.http_client import OutboundHTTPError, fetch_safe
from quantv2.data.url_safety import safe_external_url
from url_safety import safe_external_url
from quantv2.core.workload_limits import (
    WorkloadLimitError,
    validate_date_range,
    validate_series_rows,
    validate_ticker_count,
)

logger = get_safe_logger(__name__)

REQUIRED_OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]
CACHE_SCHEMA_VERSION = "v1"
DEFAULT_DATA_PROVIDER = "yfinance"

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


def _sanitize_ticker(ticker: object) -> str:
    """Return a single-line log-safe ticker label, defaulting to 'unknown' when empty."""
    raw = ticker.strip() if isinstance(ticker, str) else str(ticker or "").strip()
    if not raw:
        return "unknown"
    return _safe_log_value(raw)


def _format_bar_date(ts: object) -> str:
    """Format a bar timestamp safely for user-facing warnings and logs."""
    try:
        stamp = pd.Timestamp(ts)
    except (TypeError, ValueError):
        return _safe_log_value(ts)
    if pd.isna(stamp):
        return "unknown date"
    if stamp.hour == 0 and stamp.minute == 0 and stamp.second == 0 and stamp.microsecond == 0:
        return _safe_log_value(stamp.strftime("%Y-%m-%d"))
    return _safe_log_value(stamp.strftime("%Y-%m-%d %H:%M:%S"))


def _empty_ohlcv_with_error(message: str) -> pd.DataFrame:
    """Return an empty DataFrame carrying a validation error in attrs."""
    empty = pd.DataFrame()
    empty.attrs["validation_error"] = message
    return empty


def validate_ohlcv_bars(frame: pd.DataFrame, ticker: str) -> Optional[str]:
    """Validate OHLCV bar integrity without mutating, sorting, or dropping rows.

    Returns a short message naming the sanitized ticker and first failing bar date
    on failure, or None when all checks pass.
    """
    safe_ticker = _sanitize_ticker(ticker)
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return f"Invalid OHLCV data for {safe_ticker}: no bar data available."
    if frame.columns.duplicated().any():
        return f"Invalid OHLCV data for {safe_ticker}: duplicate columns detected."

    missing = [c for c in REQUIRED_OHLCV_COLS if c not in frame.columns]
    if missing:
        return f"Invalid OHLCV data for {safe_ticker}: missing required columns ({', '.join(missing)})."

    if not isinstance(frame.index, pd.DatetimeIndex):
        first_idx = _safe_log_value(frame.index[0])
        return f"Invalid OHLCV data for {safe_ticker}: index is not a DatetimeIndex (first index value: {first_idx})."

    nat_mask = frame.index.isna()
    if nat_mask.any():
        first_pos = list(nat_mask).index(True)
        return f"Invalid OHLCV data for {safe_ticker}: missing timestamp (NaT) at row {first_pos}."

    dup_mask = frame.index.duplicated(keep="first")
    if dup_mask.any():
        dup_pos = list(dup_mask).index(True)
        bad_date = _format_bar_date(frame.index[dup_pos])
        return f"Invalid OHLCV data for {safe_ticker}: duplicate timestamp on {bad_date}."

    for idx in range(1, len(frame.index)):
        if frame.index[idx] < frame.index[idx - 1]:
            bad_date = _format_bar_date(frame.index[idx])
            return f"Invalid OHLCV data for {safe_ticker}: out-of-order timestamp on {bad_date}."

    numeric: Dict[str, pd.Series] = {}
    earliest_nonfinite: Optional[tuple[int, str]] = None
    for col in REQUIRED_OHLCV_COLS:
        series = pd.to_numeric(frame[col], errors="coerce")
        numeric[col] = series
        for row_idx, val in enumerate(series.tolist()):
            if pd.isna(val) or not math.isfinite(float(val)):
                if earliest_nonfinite is None or row_idx < earliest_nonfinite[0]:
                    earliest_nonfinite = (row_idx, col)
                break
    if earliest_nonfinite is not None:
        row_idx, col = earliest_nonfinite
        bad_date = _format_bar_date(frame.index[row_idx])
        return f"Invalid OHLCV data for {safe_ticker}: non-numeric or non-finite {col} value on {bad_date}."

    open_vals = numeric["Open"].tolist()
    high_vals = numeric["High"].tolist()
    low_vals = numeric["Low"].tolist()
    close_vals = numeric["Close"].tolist()
    vol_vals = numeric["Volume"].tolist()
    price_cols = (
        ("Open", open_vals),
        ("High", high_vals),
        ("Low", low_vals),
        ("Close", close_vals),
    )

    for row_idx in range(len(frame.index)):
        reason: Optional[str] = None
        for col, col_vals in price_cols:
            val = float(col_vals[row_idx])
            if val < 0:
                reason = f"negative price in {col}"
                break
            if val == 0:
                reason = f"non-positive price in {col}"
                break
        if reason is None and float(vol_vals[row_idx]) < 0:
            reason = "negative volume"
        if reason is None:
            o = float(open_vals[row_idx])
            h = float(high_vals[row_idx])
            lo = float(low_vals[row_idx])
            c = float(close_vals[row_idx])
            if h < o or h < c or h < lo:
                reason = "high is below open, close, or low"
            elif lo > o or lo > c or lo > h:
                reason = "low is above open, close, or high"
        if reason is not None:
            bad_date = _format_bar_date(frame.index[row_idx])
            return f"Invalid OHLCV data for {safe_ticker}: {reason} on {bad_date}."

    return None


def _prepare_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep naive dates intact and express aware timestamps as naive UTC."""
    prices = frame[REQUIRED_OHLCV_COLS].dropna().copy()
    if isinstance(prices.index, pd.DatetimeIndex) and prices.index.tz is not None:
        prices.index = prices.index.tz_convert(None)
    return prices


@st.cache_data(ttl=900, max_entries=128, show_spinner=False)
def fetch_data(
    ticker: str,
    period: str = "5y",
    auto_adjust: bool = True,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    interval: str = "1d",
    provider: str = DEFAULT_DATA_PROVIDER,
    schema_version: str = CACHE_SCHEMA_VERSION,
) -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance with corporate-action adjustment."""
    _ = (provider, schema_version)
    dl_kwargs = dict(interval=interval, auto_adjust=auto_adjust, progress=False)
    try:
        validate_date_range(start_date, end_date)
    except WorkloadLimitError as exc:
        logger.warning("Workload limit rejected fetch_data for %s: %s", _sanitize_ticker(ticker), _safe_log_value(exc))
        return _empty_ohlcv_with_error(str(exc))

    dl_kwargs = dict(interval="1d", auto_adjust=auto_adjust, progress=False)
    if start_date and end_date:
        dl_kwargs["start"] = start_date
        dl_kwargs["end"] = end_date
    else:
        dl_kwargs["period"] = period

    df = yf.download(ticker, **dl_kwargs)
    if df.empty:
        return pd.DataFrame()
    try:
        validate_series_rows(df, ticker=_sanitize_ticker(ticker))
    except WorkloadLimitError as exc:
        logger.warning("Workload limit rejected series for %s: %s", _sanitize_ticker(ticker), _safe_log_value(exc))
        return _empty_ohlcv_with_error(str(exc))
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.columns.duplicated().any():
        err = f"Invalid OHLCV data for {_sanitize_ticker(ticker)}: duplicate columns detected."
        logger.warning("%s", err)
        return _empty_ohlcv_with_error(err)
    missing = [c for c in REQUIRED_OHLCV_COLS if c not in df.columns]
    if missing:
        logger.warning("Incomplete OHLCV columns for %s (missing %s)", _safe_log_value(ticker), missing)
        return pd.DataFrame()
    prices = _prepare_ohlcv(df)
    if not prices.empty:
        err = validate_ohlcv_bars(prices, ticker)
        if err is not None:
            logger.warning("%s", err)
            return _empty_ohlcv_with_error(err)
    return prices


@st.cache_data(ttl=900, max_entries=32, show_spinner=False)
def _fetch_multi_bundle(
    tickers: list,
    period: str = "5y",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    interval: str = "1d",
    auto_adjust: bool = True,
    provider: str = DEFAULT_DATA_PROVIDER,
    schema_version: str = CACHE_SCHEMA_VERSION,
) -> tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Fetch multi-ticker OHLCV data and per-ticker validation issues in one cached call."""
    _ = (provider, schema_version)
    data: Dict[str, pd.DataFrame] = {}
    issues: Dict[str, str] = {}
    failed_validation: set[str] = set()
    if not tickers:
        return data, issues

    dl_kwargs = dict(interval=interval, group_by="ticker", auto_adjust=auto_adjust, threads=True, progress=False)
    validate_ticker_count(tickers, context="multi-ticker fetch")
    validate_date_range(start_date, end_date)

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
                    if t_frame.columns.duplicated().any():
                        err = f"Invalid OHLCV data for {_sanitize_ticker(t)}: duplicate columns detected."
                        logger.warning("%s", err)
                        issues[t] = err
                        failed_validation.add(t)
                        continue
                    if not all(col in t_frame.columns for col in REQUIRED_OHLCV_COLS):
                        logger.warning("Batch frame for %s missing required OHLCV columns; falling back.", _safe_log_value(t))
                        continue
                    sub = _prepare_ohlcv(t_frame)
                    if not sub.empty:
                        err = validate_ohlcv_bars(sub, t)
                        if err is not None:
                            logger.warning("%s", err)
                            issues[t] = err
                            failed_validation.add(t)
                            continue
                    if len(sub) > 100:
                        data[t] = sub
                except Exception as exc:
                    logger.warning("Failed extracting batch OHLCV for %s: %s", _safe_log_value(t), _safe_log_value(exc))

    for t in tickers:
        if t not in data and t not in failed_validation:
            df = fetch_data(
                t,
                period,
                auto_adjust=auto_adjust,
                start_date=start_date,
                end_date=end_date,
                interval=interval,
                provider=provider,
                schema_version=schema_version,
            )
            err = df.attrs.get("validation_error")
            if err:
                issues[t] = err
            elif not df.empty and len(df) > 100:
                data[t] = df
    return data, issues


def fetch_multi(
    tickers: list,
    period: str = "5y",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    interval: str = "1d",
    auto_adjust: bool = True,
    provider: str = DEFAULT_DATA_PROVIDER,
    schema_version: str = CACHE_SCHEMA_VERSION,
) -> Dict[str, pd.DataFrame]:
    """Fetch OHLCV data for multiple tickers in a concurrent batch with per-ticker fallback."""
    data, _ = _fetch_multi_bundle(
        tickers,
        period,
        start_date=start_date,
        end_date=end_date,
        interval=interval,
        auto_adjust=auto_adjust,
        provider=provider,
        schema_version=schema_version,
    )
    return {k: v.copy() for k, v in data.items()}


def fetch_multi_with_issues(
    tickers: list,
    period: str = "5y",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    interval: str = "1d",
    auto_adjust: bool = True,
    provider: str = DEFAULT_DATA_PROVIDER,
    schema_version: str = CACHE_SCHEMA_VERSION,
) -> tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Fetch multi-ticker OHLCV data along with per-ticker validation warning messages."""
    data, issues = _fetch_multi_bundle(
        tickers,
        period,
        start_date=start_date,
        end_date=end_date,
        interval=interval,
        auto_adjust=auto_adjust,
        provider=provider,
        schema_version=schema_version,
    )
    return {k: v.copy() for k, v in data.items()}, dict(issues)


fetch_multi.clear = _fetch_multi_bundle.clear
fetch_multi_with_issues.clear = _fetch_multi_bundle.clear


def _safe_http_url(url: object) -> str:
    return safe_external_url(url)


def fetch_safe_provider_bytes(
    provider: str,
    url: Optional[str] = None,
    *,
    expected_content_types: Optional[tuple[str, ...]] = None,
    transport: Optional[object] = None,
) -> Optional[bytes]:
    """Fetch an external provider resource via centralized HTTP policy, returning None on policy/transport failure."""
    try:
        response = fetch_safe(
            provider,
            url,
            expected_content_types=expected_content_types,
            transport=transport,  # type: ignore[arg-type]
        )
        return response.content
    except OutboundHTTPError as exc:
        logger.warning("Outbound HTTP request blocked or failed for provider %s: %s", _safe_log_value(provider), _safe_log_value(exc))
        return None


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


@st.cache_data(ttl=600, max_entries=64, show_spinner=False)
def fetch_ticker_news(
    ticker: str,
    category: str = "Stock News",
    max_items: int = 8,
    provider: str = DEFAULT_DATA_PROVIDER,
    schema_version: str = CACHE_SCHEMA_VERSION,
) -> List[dict]:
    """Fetch and normalize Yahoo Finance news items for a single ticker."""
    _ = (provider, schema_version)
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


@st.cache_data(ttl=600, max_entries=32, show_spinner=False)
def fetch_category_news(
    category: str = "All Categories",
    limit: int = 20,
    provider: str = DEFAULT_DATA_PROVIDER,
    schema_version: str = CACHE_SCHEMA_VERSION,
) -> List[dict]:
    """Fetch deduplicated market news for one category or across all categories."""
    _ = (provider, schema_version)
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
