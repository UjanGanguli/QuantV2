# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
"""Offline tests for external URL validation across data layer and views."""

from __future__ import annotations

import csv
import io
from unittest.mock import MagicMock, patch

import pytest

from quantv2.data import data_layer
from quantv2.data.url_safety import safe_external_url
from quantv2.ui.views import safe_external_url as views_safe_external_url
from quantv2.ui.views.helpers import render_accessible_image
from quantv2.ui.views.news import render_news_cards


@pytest.mark.parametrize(
    "raw_url,expected",
    [
        ("https://finance.yahoo.com/news/nifty-record.html", "https://finance.yahoo.com/news/nifty-record.html"),
        ("https://example.com/article?id=1&lang=en", "https://example.com/article?id=1&lang=en"),
        ("https://example.com/article#section-2", "https://example.com/article#section-2"),
        ("https://example.com:443/news", "https://example.com:443/news"),
        ("HTTPS://Example.COM/Path", "HTTPS://Example.COM/Path"),
        ("  https://reuters.com/markets/india  ", "https://reuters.com/markets/india"),
    ],
)
def test_safe_external_url_accepts_valid_https(raw_url, expected):
    assert safe_external_url(raw_url) == expected
    assert views_safe_external_url(raw_url) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        None,
        123,
        {},
        "",
        "   ",
        "http://example.com/news",
        "javascript:alert(1)",
        "JaVaScRiPt:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "file:///etc/passwd",
        "vbscript:msgbox(1)",
        "ftp://example.com/file",
        "//evil.com/path",
        "https://",
        "https:///path",
        "https://:443/path",
        "https://example.com:notaport/a",
        "https://example.com:99999/a",
        "https://example.com:0/a",
        "not-a-url",
        "https://evil.com\\path",
        "https://example.com/a b",
        "https://user:pass@example.com/news",
        "https://user@example.com/news",
        "https://@example.com/news",
        "https://example.com/\nnews",
        "https://example.com/\rnews",
        "https://example.com/\x00news",
        "https://example.com/\tnews",
        "https://example.com/\x1b[31m",
    ],
)
def test_safe_external_url_rejects_unsafe_inputs(bad_url):
    assert safe_external_url(bad_url) == ""


def test_data_layer_normalize_news_item_validates_links():
    assert data_layer._safe_http_url("http://example.com/news") == ""
    assert data_layer._safe_http_url("javascript:alert(1)") == ""
    assert data_layer._safe_http_url("https://example.com/news") == "https://example.com/news"

    unsafe_item = data_layer._normalize_news_item(
        {
            "title": "Unsafe link story",
            "publisher": "Wire",
            "link": "https://user:pass@example.com/news",
            "providerPublishTime": 1796200000,
        },
        source_ticker="TCS.NS",
        category="IT & Technology",
    )
    assert unsafe_item is not None
    assert unsafe_item["link"] == ""

    valid_item = data_layer._normalize_news_item(
        {
            "title": "Valid HTTPS story",
            "publisher": "Wire",
            "content": {
                "title": "Valid HTTPS story",
                "clickThroughUrl": {"url": "https://example.com/story?a=1&b=2"},
                "pubDate": "2026-12-01T14:35:00Z",
            },
        },
        source_ticker="TCS.NS",
        category="IT & Technology",
    )
    assert valid_item is not None
    assert valid_item["link"] == "https://example.com/story?a=1&b=2"


def test_render_news_cards_escapes_valid_https_link():
    articles = [
        {
            "title": "Valid story",
            "link": 'https://example.com/news?a=1&b="2"',
            "publisher": "Desk",
            "category": "Equities",
            "published_at": "2026-12-28",
            "tone": "Positive",
            "summary": "Summary text.",
        }
    ]
    with patch("quantv2.ui.views.news.st") as mock_st:
        mock_st.columns.side_effect = lambda spec, *a, **kw: [
            MagicMock() for _ in range(len(spec) if isinstance(spec, (list, tuple)) else int(spec))
        ]
        render_news_cards(articles)

    mock_st.link_button.assert_not_called()
    html_calls = [
        call.args[0]
        for call in mock_st.markdown.call_args_list
        if call.kwargs.get("unsafe_allow_html") is True
    ]
    assert len(html_calls) == 1
    anchor = html_calls[0]
    assert "<a " in anchor
    assert 'target="_blank"' in anchor
    assert 'rel="noopener noreferrer"' in anchor
    assert 'href="https://example.com/news?a=1&amp;b=&quot;2&quot;"' in anchor

    csv_text = mock_st.download_button.call_args.kwargs["data"].decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert rows[0]["link"] == 'https://example.com/news?a=1&b="2"'


@pytest.mark.parametrize(
    "bad_link",
    [
        "javascript:alert(1)",
        "http://example.com/news",
        "https://user:pass@example.com/news",
    ],
)
def test_render_news_cards_blocks_unsafe_link_and_sanitizes_csv(bad_link):
    articles = [
        {
            "title": "Blocked story",
            "link": bad_link,
            "publisher": "Desk",
            "category": "Equities",
            "published_at": "2026-12-28",
            "tone": "Neutral",
            "summary": "Summary text.",
        }
    ]
    with patch("quantv2.ui.views.news.st") as mock_st:
        mock_st.columns.side_effect = lambda spec, *a, **kw: [
            MagicMock() for _ in range(len(spec) if isinstance(spec, (list, tuple)) else int(spec))
        ]
        render_news_cards(articles)

    mock_st.link_button.assert_not_called()
    for call in mock_st.markdown.call_args_list:
        text = str(call.args[0]) if call.args else ""
        assert "<a " not in text
        assert "href=" not in text

    caption_values = [call.args[0] for call in mock_st.caption.call_args_list if call.args]
    assert "Link unavailable" in caption_values

    csv_text = mock_st.download_button.call_args.kwargs["data"].decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert rows[0]["link"] == ""


def test_render_news_cards_leaves_empty_link_blank():
    articles = [
        {
            "title": "No link story",
            "link": "",
            "publisher": "Desk",
            "category": "Equities",
            "published_at": "2026-12-28",
            "tone": "Neutral",
            "summary": "Summary text.",
        }
    ]
    with patch("quantv2.ui.views.news.st") as mock_st:
        mock_st.columns.side_effect = lambda spec, *a, **kw: [
            MagicMock() for _ in range(len(spec) if isinstance(spec, (list, tuple)) else int(spec))
        ]
        render_news_cards(articles)

    mock_st.link_button.assert_not_called()
    caption_values = [call.args[0] for call in mock_st.caption.call_args_list if call.args]
    assert "Link unavailable" not in caption_values


def test_render_accessible_image_validates_external_src():
    assert render_accessible_image("assets/logo.png", "Logo") == '<img src="assets/logo.png" alt="Logo">'
    assert render_accessible_image("assets/logo.png?v=1:2", "Logo") == '<img src="assets/logo.png?v=1:2" alt="Logo">'
    assert (
        render_accessible_image("https://example.com/logo.png", "Remote logo")
        == '<img src="https://example.com/logo.png" alt="Remote logo">'
    )

    for bad_src in (
        "javascript:alert(1)",
        "data:image/svg+xml,<svg/>",
        "http://example.com/logo.png",
        "//evil.com/logo.png",
        "assets/logo.png\\bad",
        "assets/logo\n.png",
    ):
        rendered = render_accessible_image(bad_src, "Alt <text>")
        assert "<img" not in rendered
        assert rendered == "<span>Alt &lt;text&gt;</span>"
        assert render_accessible_image(bad_src, decorative=True) == ""
