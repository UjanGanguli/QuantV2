# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Offline tests for views.helpers."""


import re
from pathlib import Path

import pytest

from views.helpers import (
    FACTOR_TOOLTIPS,
MIN_TRADING_DAYS_WARNING,
  contrast_ratio,
    count_active_holdings,
    get_print_friendly_css,
    render_accessible_image,
    render_metric_card,
short_window_warning,
)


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
def test_factor_tooltips_provide_concise_definitions():
    expected_keys = {"momentum", "mean_reversion", "volume", "signal_score"}
    assert set(FACTOR_TOOLTIPS.keys()) == expected_keys
    for key, text in FACTOR_TOOLTIPS.items():
        cleaned = text.strip()
        assert cleaned, f"Empty tooltip for {key}"
        assert cleaned.endswith(".")
def test_get_print_friendly_css_disabled_and_enabled():
    assert get_print_friendly_css(False) == ""
    css = get_print_friendly_css(True)
    assert "stSidebar" in css
    assert "@media print" in css
    assert "overflow: visible" in css


def test_render_accessible_image_informative_and_decorative():
    informative = render_accessible_image("assets/logo.png", "QuantEngine v2 logo", width="180")
    assert 'alt="QuantEngine v2 logo"' in informative
    assert 'aria-hidden="true"' not in informative
    assert 'width="180"' in informative

    decorative = render_accessible_image("assets/divider.png", decorative=True)
    assert 'alt=""' in decorative
    assert 'aria-hidden="true"' in decorative

    with pytest.raises(ValueError, match="non-empty alt text"):
        render_accessible_image("assets/logo.png", "   ")


def test_repo_images_have_alt_text():
    repo_root = Path(__file__).resolve().parent.parent
    targets = [repo_root / "app.py", repo_root / "README.md"]
    targets.extend((repo_root / "views").glob("*.py"))
    targets.extend((repo_root / "docs").rglob("*.md"))

    img_tag_re = re.compile(r"<img\b([^>]*)>", re.IGNORECASE)
    alt_attr_re = re.compile(r'\balt\s*=\s*(?:"([^"]*)"|\'([^\']*)\')', re.IGNORECASE)
    md_img_re = re.compile(r"!\[([^\]]*)\]\([^)]+\)")

    for path in targets:
        text = path.read_text(encoding="utf-8")
        for match in img_tag_re.finditer(text):
            attrs = match.group(1)
            alt_match = alt_attr_re.search(attrs)
            assert alt_match is not None, f"Missing alt attribute in {path}: {match.group(0)}"
            alt_val = (alt_match.group(1) or alt_match.group(2) or "").strip()
            is_decorative = 'aria-hidden="true"' in attrs or "aria-hidden='true'" in attrs
            assert alt_val or is_decorative, f"Empty alt without aria-hidden in {path}: {match.group(0)}"
        for match in md_img_re.finditer(text):
            assert match.group(1).strip(), f"Missing markdown image alt text in {path}: {match.group(0)}"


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
