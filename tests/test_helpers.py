# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Offline tests for views.helpers."""


import re
from pathlib import Path

import pytest

from views.helpers import render_accessible_image, render_metric_card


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
