# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Offline tests for views.helpers."""


import pytest

from views.helpers import MIN_TRADING_DAYS_WARNING, render_metric_card, short_window_warning


def test_render_metric_card_shows_label_and_value():
    html = render_metric_card("Sharpe Ratio", "1.42")
    assert '<div class="metric-card">' in html
    assert '<div class="metric-label">Sharpe Ratio</div>' in html
    assert '<div class="metric-value ">1.42</div>' in html


def test_render_metric_card_includes_css_class():
    html = render_metric_card("Volatility", "12.3%", css_class="highlight")
    assert '<div class="metric-value highlight">12.3%</div>' in html


def test_render_metric_card_handles_empty_strings():
    html = render_metric_card("", "")
    assert '<div class="metric-label"></div>' in html
    assert '<div class="metric-value "></div>' in html


@pytest.mark.parametrize(
    "label,value,css_class,expected",
    [
        ("<script>alert(1)</script>", "1", "", "&lt;script&gt;"),
        ("Label", "<img src=x onerror=alert(1)>", "", "&lt;img"),
        ("Label", "1", '"><script>', "&quot;&gt;&lt;script&gt;"),
        ("A & B", "1 < 2", "", "A &amp; B"),
    ],
)
def test_render_metric_card_escapes_html(label, value, css_class, expected):
    html = render_metric_card(label, value, css_class=css_class)
    assert expected in html
    assert "<script>" not in html
    assert "<img" not in html


def test_short_window_warning_just_below_threshold():
    warning = short_window_warning(MIN_TRADING_DAYS_WARNING - 1)
    assert warning is not None
    assert str(MIN_TRADING_DAYS_WARNING - 1) in warning
    assert str(MIN_TRADING_DAYS_WARNING) in warning


def test_short_window_warning_at_threshold():
    assert short_window_warning(MIN_TRADING_DAYS_WARNING) is None


@pytest.mark.parametrize("trading_days", [0, 1, 10, MIN_TRADING_DAYS_WARNING - 1])
def test_short_window_warning_flags_short_windows_with_day_count(trading_days):
    warning = short_window_warning(trading_days)
    assert warning is not None
    assert str(trading_days) in warning
    assert str(MIN_TRADING_DAYS_WARNING) in warning


@pytest.mark.parametrize("trading_days", [MIN_TRADING_DAYS_WARNING, 21, 60, 252])
def test_short_window_warning_returns_none_for_normal_windows(trading_days):
    assert short_window_warning(trading_days) is None
