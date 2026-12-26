# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Offline tests for views.helpers."""


import pytest

from views.helpers import contrast_ratio, render_metric_card
from views.helpers import count_active_holdings, render_metric_card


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


@pytest.mark.parametrize(
    "fg,bg",
    [
        # Dark theme metric card colors against #1a1a28
        ("#a8a8c0", "#1a1a28"),
        ("#e8e8ef", "#1a1a28"),
        ("#00e88f", "#1a1a28"),
        ("#ff6b78", "#1a1a28"),
        ("#7c98ff", "#1a1a28"),
        ("#c084fc", "#1a1a28"),
        # Light theme metric card colors against #f3f4f6
        ("#374151", "#f3f4f6"),
        ("#111827", "#f3f4f6"),
        ("#047857", "#f3f4f6"),
        ("#b91c1c", "#f3f4f6"),
        ("#1d4ed8", "#f3f4f6"),
        ("#6d28d9", "#f3f4f6"),
    ],
)
def test_metric_card_colors_meet_wcag_aa_contrast(fg, bg):
    assert contrast_ratio(fg, bg) >= 4.5
def test_count_active_holdings_excludes_zero_and_handles_empty():
    assert count_active_holdings(None) == 0
    assert count_active_holdings({}) == 0
    assert count_active_holdings({"RELIANCE.NS": 0.0, "TCS.NS": 0}) == 0
    assert count_active_holdings({"RELIANCE.NS": 0.6, "TCS.NS": 0.4, "INFY.NS": 0.0}) == 2
    assert count_active_holdings({"RELIANCE.NS": 1.0}) == 1
