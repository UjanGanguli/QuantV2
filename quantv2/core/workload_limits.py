# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Centralized workload safety limits for data fetching and quantitative analysis."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Optional, Sequence


class WorkloadLimitError(ValueError):
    """Raised when an analysis request exceeds configured safety bounds."""


@dataclass(frozen=True)
class WorkloadLimits:
    """Explicit upper bounds for analysis requests and series sizes."""

    max_tickers_per_request: int = 25
    max_watchlist_entries: int = 30
    max_preset_tickers: int = 25
    max_date_range_days: int = 3653
    max_series_rows: int = 5000


DEFAULT_WORKLOAD_LIMITS = WorkloadLimits()


def _read_positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def get_workload_limits() -> WorkloadLimits:
    """Return active workload limits, honoring positive integer environment overrides."""
    return WorkloadLimits(
        max_tickers_per_request=_read_positive_int_env(
            "QUANTV2_MAX_TICKERS", DEFAULT_WORKLOAD_LIMITS.max_tickers_per_request
        ),
        max_watchlist_entries=_read_positive_int_env(
            "QUANTV2_MAX_WATCHLIST_ENTRIES", DEFAULT_WORKLOAD_LIMITS.max_watchlist_entries
        ),
        max_preset_tickers=_read_positive_int_env(
            "QUANTV2_MAX_PRESET_TICKERS", DEFAULT_WORKLOAD_LIMITS.max_preset_tickers
        ),
        max_date_range_days=_read_positive_int_env(
            "QUANTV2_MAX_DATE_RANGE_DAYS", DEFAULT_WORKLOAD_LIMITS.max_date_range_days
        ),
        max_series_rows=_read_positive_int_env(
            "QUANTV2_MAX_SERIES_ROWS", DEFAULT_WORKLOAD_LIMITS.max_series_rows
        ),
    )


def _coerce_date(value: object) -> Optional[date]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value.strip())
    raise ValueError(f"Unsupported date value: {value!r}")


def validate_ticker_count(
    tickers: Sequence[str],
    *,
    max_count: Optional[int] = None,
    context: str = "request",
) -> list[str]:
    """Validate that ticker count is within [1, max_count] without silently dropping symbols."""
    limit = max_count if max_count is not None else get_workload_limits().max_tickers_per_request
    cleaned = [str(t).strip() for t in tickers if str(t).strip()]
    if not cleaned:
        raise WorkloadLimitError(f"No symbols provided for {context}. Please select between 1 and {limit} symbols.")
    if len(cleaned) > limit:
        raise WorkloadLimitError(
            f"Too many symbols for {context} ({len(cleaned)} provided). "
            f"Accepted range is 1 to {limit} symbols; please remove {len(cleaned) - limit} symbol(s)."
        )
    return cleaned


def validate_date_range(
    start_date: object,
    end_date: object,
    *,
    max_days: Optional[int] = None,
) -> None:
    """Validate that a custom date range is ordered and does not exceed max_days."""
    if not start_date or not end_date:
        return
    limit = max_days if max_days is not None else get_workload_limits().max_date_range_days
    try:
        start_dt = _coerce_date(start_date)
        end_dt = _coerce_date(end_date)
    except ValueError:
        return
    if start_dt is None or end_dt is None:
        return
    if start_dt >= end_dt:
        raise WorkloadLimitError("Start date must be earlier than end date.")
    span_days = (end_dt - start_dt).days
    if span_days > limit:
        raise WorkloadLimitError(
            f"Selected date range spans {span_days} days, exceeding the maximum of {limit} days "
            f"(accepted range: 1 to {limit} days). Please shorten the date range."
        )


def validate_series_rows(
    frame_or_len: Any,
    *,
    ticker: str = "",
    max_rows: Optional[int] = None,
) -> None:
    """Validate that a price series row count does not exceed max_rows."""
    limit = max_rows if max_rows is not None else get_workload_limits().max_series_rows
    row_count = int(frame_or_len) if isinstance(frame_or_len, int) else len(frame_or_len)
    if row_count > limit:
        label = f" for {ticker}" if ticker else ""
        raise WorkloadLimitError(
            f"Price series{label} has {row_count} rows, exceeding the maximum of {limit} rows "
            f"(accepted range: up to {limit} rows). Please narrow the date range."
        )


def validate_preset_workload(preset: dict, *, limits: Optional[WorkloadLimits] = None) -> None:
    """Validate ticker count and date range inside an imported preset payload."""
    active = limits or get_workload_limits()
    raw_tickers = preset.get("cs_universe_tickers")
    if isinstance(raw_tickers, list) and raw_tickers:
        validate_ticker_count(raw_tickers, max_count=active.max_preset_tickers, context="preset universe")
    validate_date_range(preset.get("start_date"), preset.get("end_date"), max_days=active.max_date_range_days)
