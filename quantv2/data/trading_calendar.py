# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Exchange trading calendar for session-aware backtest dates, holding periods, and annualization."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Iterable, Optional, Sequence

import pandas as pd


@dataclass(frozen=True)
class ExchangeCalendar:
    """Immutable exchange trading calendar with holidays, special sessions, and coverage metadata."""

    exchange: str
    source: str
    year_coverage: tuple[int, int]
    holidays: frozenset[date] = field(default_factory=frozenset)
    special_sessions: frozenset[date] = field(default_factory=frozenset)

    def is_covered(self, dt: date) -> bool:
        """Return True if dt's year is within the calendar's coverage window."""
        return self.year_coverage[0] <= dt.year <= self.year_coverage[1]

    def is_trading_session(self, dt: date) -> bool:
        """Return True if dt is a tradable exchange session."""
        if dt in self.special_sessions:
            return True
        if dt in self.holidays:
            return False
        return dt.weekday() < 5


# Representative NSE Equity holidays (2020-2026) and special sessions (e.g., Muhurat / DR tests)
_NSE_HOLIDAYS: frozenset[date] = frozenset(
    {
        # 2020
        date(2020, 2, 21),
        date(2020, 3, 10),
        date(2020, 4, 2),
        date(2020, 4, 6),
        date(2020, 4, 10),
        date(2020, 4, 14),
        date(2020, 5, 1),
        date(2020, 5, 25),
        date(2020, 10, 2),
        date(2020, 11, 16),
        date(2020, 11, 30),
        date(2020, 12, 25),
        # 2021
        date(2021, 1, 26),
        date(2021, 3, 11),
        date(2021, 3, 29),
        date(2021, 4, 2),
        date(2021, 4, 14),
        date(2021, 4, 21),
        date(2021, 5, 13),
        date(2021, 7, 21),
        date(2021, 8, 19),
        date(2021, 9, 10),
        date(2021, 10, 15),
        date(2021, 11, 4),
        date(2021, 11, 5),
        date(2021, 11, 19),
        # 2022
        date(2022, 1, 26),
        date(2022, 3, 1),
        date(2022, 3, 18),
        date(2022, 4, 14),
        date(2022, 4, 15),
        date(2022, 5, 3),
        date(2022, 8, 9),
        date(2022, 8, 15),
        date(2022, 8, 31),
        date(2022, 10, 5),
        date(2022, 10, 24),
        date(2022, 10, 26),
        date(2022, 11, 8),
        # 2023
        date(2023, 1, 26),
        date(2023, 3, 7),
        date(2023, 3, 30),
        date(2023, 4, 4),
        date(2023, 4, 7),
        date(2023, 4, 14),
        date(2023, 5, 1),
        date(2023, 6, 29),
        date(2023, 8, 15),
        date(2023, 9, 19),
        date(2023, 10, 2),
        date(2023, 10, 24),
        date(2023, 11, 14),
        date(2023, 11, 27),
        date(2023, 12, 25),
        # 2024
        date(2024, 1, 22),
        date(2024, 1, 26),
        date(2024, 3, 8),
        date(2024, 3, 25),
        date(2024, 3, 29),
        date(2024, 4, 11),
        date(2024, 4, 17),
        date(2024, 5, 1),
        date(2024, 5, 20),
        date(2024, 6, 17),
        date(2024, 7, 17),
        date(2024, 8, 15),
        date(2024, 10, 2),
        date(2024, 11, 1),
        date(2024, 11, 15),
        date(2024, 11, 20),
        date(2024, 12, 25),
        # 2025
        date(2025, 2, 26),
        date(2025, 3, 14),
        date(2025, 3, 31),
        date(2025, 4, 10),
        date(2025, 4, 14),
        date(2025, 4, 18),
        date(2025, 5, 1),
        date(2025, 8, 15),
        date(2025, 8, 27),
        date(2025, 10, 2),
        date(2025, 10, 21),
        date(2025, 10, 22),
        date(2025, 11, 5),
        date(2025, 12, 25),
        # 2026
        date(2026, 1, 26),
        date(2026, 3, 3),
        date(2026, 3, 26),
        date(2026, 3, 31),
        date(2026, 4, 3),
        date(2026, 4, 14),
        date(2026, 5, 1),
        date(2026, 5, 28),
        date(2026, 6, 26),
        date(2026, 9, 14),
        date(2026, 10, 2),
        date(2026, 10, 20),
        date(2026, 11, 10),
        date(2026, 11, 24),
        date(2026, 12, 25),
    }
)

_NSE_SPECIAL_SESSIONS: frozenset[date] = frozenset(
    {
        date(2020, 11, 14),  # Muhurat Trading (Saturday)
        date(2024, 3, 2),  # NSE Special Live Trading Session (Saturday)
        date(2024, 5, 18),  # NSE Special Live Trading Session (Saturday)
        date(2025, 2, 1),  # Union Budget Special Session (Saturday)
    }
)

NSE_CALENDAR = ExchangeCalendar(
    exchange="NSE",
    source="NSE India Equity Holiday & Special Session Schedule",
    year_coverage=(2020, 2026),
    holidays=_NSE_HOLIDAYS,
    special_sessions=_NSE_SPECIAL_SESSIONS,
)


@dataclass(frozen=True)
class RebalanceResolution:
    """Result of resolving a requested rebalance date to an exchange trading session."""

    requested_date: date
    resolved_date: Optional[date]
    shifted: bool
    shift_reason: str
    used_fallback: bool = False


@dataclass(frozen=True)
class CalendarAudit:
    """Audit report comparing observed price dates against an exchange calendar."""

    exchange: str
    source: str
    year_coverage: tuple[int, int]
    holiday_rows: tuple[date, ...]
    missing_sessions: tuple[date, ...]
    missing_coverage_years: tuple[int, ...]
    used_fallback: bool
    warnings: tuple[str, ...]


def _to_date(value: object) -> date:
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


def _normalize_available_dates(available_dates: Optional[Iterable[object]]) -> list[date]:
    if available_dates is None:
        return []
    return sorted({_to_date(d) for d in available_dates})


def resolve_rebalance_date(
    requested_date: object,
    available_dates: Optional[Iterable[object]] = None,
    calendar: ExchangeCalendar = NSE_CALENDAR,
) -> RebalanceResolution:
    """Resolve a requested rebalance date to the next valid trading session."""
    req = _to_date(requested_date)
    avail = _normalize_available_dates(available_dates)
    avail_set = set(avail)

    if not calendar.is_covered(req):
        if avail:
            candidates = [d for d in avail if d >= req]
            resolved = candidates[0] if candidates else None
            return RebalanceResolution(
                requested_date=req,
                resolved_date=resolved,
                shifted=resolved is not None and resolved != req,
                shift_reason="fallback_to_price_dates",
                used_fallback=True,
            )
        return RebalanceResolution(
            requested_date=req,
            resolved_date=req if req.weekday() < 5 else None,
            shifted=False,
            shift_reason="fallback_outside_coverage",
            used_fallback=True,
        )

    reason = ""
    if req in calendar.holidays:
        reason = "holiday"
    elif req.weekday() >= 5 and req not in calendar.special_sessions:
        reason = "weekend"

    candidate = req
    max_search_days = 30
    for _ in range(max_search_days):
        if calendar.is_trading_session(candidate):
            if not avail_set or candidate in avail_set:
                return RebalanceResolution(
                    requested_date=req,
                    resolved_date=candidate,
                    shifted=candidate != req,
                    shift_reason=reason if candidate != req else "",
                    used_fallback=False,
                )
            if not reason:
                reason = "missing_price_bar"
        candidate += timedelta(days=1)

    if avail:
        candidates = [d for d in avail if d >= req]
        resolved = candidates[0] if candidates else None
        return RebalanceResolution(
            requested_date=req,
            resolved_date=resolved,
            shifted=resolved is not None and resolved != req,
            shift_reason="fallback_to_price_dates",
            used_fallback=True,
        )

    return RebalanceResolution(
        requested_date=req,
        resolved_date=None,
        shifted=False,
        shift_reason="no_session_found",
        used_fallback=False,
    )


def count_trading_sessions(
    start_date: object,
    end_date: object,
    *,
    available_dates: Optional[Iterable[object]] = None,
    calendar: ExchangeCalendar = NSE_CALENDAR,
) -> tuple[int, bool]:
    """Count trading sessions in (start_date, end_date], falling back to price dates if coverage is missing."""
    start_dt = _to_date(start_date)
    end_dt = _to_date(end_date)
    if end_dt <= start_dt:
        return 0, False

    if not calendar.is_covered(start_dt) or not calendar.is_covered(end_dt):
        avail = _normalize_available_dates(available_dates)
        if avail:
            return sum(1 for d in avail if start_dt < d <= end_dt), True
        # Weekday fallback if neither calendar nor price dates cover the span
        cur = start_dt + timedelta(days=1)
        count = 0
        while cur <= end_dt:
            if cur.weekday() < 5:
                count += 1
            cur += timedelta(days=1)
        return count, True

    cur = start_dt + timedelta(days=1)
    count = 0
    while cur <= end_dt:
        if calendar.is_trading_session(cur):
            count += 1
        cur += timedelta(days=1)
    return count, False


def sessions_per_year_for_range(
    dates_index: Sequence[object] | pd.DatetimeIndex,
    calendar: ExchangeCalendar = NSE_CALENDAR,
) -> tuple[float, bool]:
    """Compute effective trading sessions per year for the selected date range."""
    dates = _normalize_available_dates(dates_index)
    if len(dates) < 2:
        return 252.0, True

    start_dt, end_dt = dates[0], dates[-1]
    if not calendar.is_covered(start_dt) or not calendar.is_covered(end_dt):
        span_years = max((end_dt - start_dt).days / 365.25, 1.0 / 252.0)
        observed_rate = min(max(len(dates) / span_years, 200.0), 265.0)
        return float(observed_rate), True

    cur = start_dt
    session_count = 0
    while cur <= end_dt:
        if calendar.is_trading_session(cur):
            session_count += 1
        cur += timedelta(days=1)

    span_years = max((end_dt - start_dt).days / 365.25, 1.0 / 252.0)
    if session_count <= 0:
        return 252.0, True
    return float(session_count / span_years), False


def audit_price_dates(
    dates_index: Sequence[object] | pd.DatetimeIndex,
    calendar: ExchangeCalendar = NSE_CALENDAR,
) -> CalendarAudit:
    """Audit observed price dates for holiday rows, missing sessions, and missing calendar coverage."""
    dates = _normalize_available_dates(dates_index)
    if not dates:
        return CalendarAudit(
            exchange=calendar.exchange,
            source=calendar.source,
            year_coverage=calendar.year_coverage,
            holiday_rows=(),
            missing_sessions=(),
            missing_coverage_years=(),
            used_fallback=True,
            warnings=("No price dates available; falling back to observed price index.",),
        )

    observed_set = set(dates)
    missing_years = tuple(sorted({d.year for d in dates if not calendar.is_covered(d)}))
    holiday_rows = tuple(sorted(d for d in dates if calendar.is_covered(d) and d in calendar.holidays))

    missing_sessions_list: list[date] = []
    cur = dates[0]
    end_dt = dates[-1]
    while cur <= end_dt:
        if calendar.is_covered(cur) and calendar.is_trading_session(cur) and cur not in observed_set:
            missing_sessions_list.append(cur)
        cur += timedelta(days=1)
    missing_sessions = tuple(missing_sessions_list)

    warnings: list[str] = []
    used_fallback = bool(missing_years)
    if missing_years:
        warnings.append(
            f"{calendar.exchange} calendar coverage ({calendar.year_coverage[0]}-{calendar.year_coverage[1]}) "
            f"is missing for year(s) {', '.join(map(str, missing_years))}; "
            "falling back to dates present in the price data."
        )
    if holiday_rows:
        sample = ", ".join(d.isoformat() for d in holiday_rows[:3])
        warnings.append(
            f"Price data contains {len(holiday_rows)} row(s) dated on known {calendar.exchange} holiday(s) ({sample})."
        )
    if missing_sessions:
        sample = ", ".join(d.isoformat() for d in missing_sessions[:3])
        warnings.append(
            f"Price data is missing {len(missing_sessions)} known {calendar.exchange} trading session(s) ({sample})."
        )

    return CalendarAudit(
        exchange=calendar.exchange,
        source=calendar.source,
        year_coverage=calendar.year_coverage,
        holiday_rows=holiday_rows,
        missing_sessions=missing_sessions,
        missing_coverage_years=missing_years,
        used_fallback=used_fallback,
        warnings=tuple(warnings),
    )
