# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
"""Offline unit tests for Markdown escaping and news card text safety."""

from __future__ import annotations

import csv
import io
from unittest.mock import MagicMock, patch

import pytest

from quantv2.ui.views import escape_markdown as views_escape_markdown
from quantv2.ui.views.helpers import escape_markdown
from quantv2.ui.views.news import render_news_cards


@pytest.mark.parametrize("raw", [None, "", "   ", "\r\n\t", "\x00\x1b"])
def test_escape_markdown_empty_and_none_inputs(raw):
    assert escape_markdown(raw) == ""
    assert views_escape_markdown(raw) == ""


def test_escape_markdown_non_string_input():
    assert escape_markdown(12345) == "12345"


def test_escape_markdown_control_punctuation_and_no_double_escape():
    raw = r"a\b `code` ```blk``` *em* _u_ [l] {c} ~s~ <script> p|q #hdr"
    expected = r"a\\b \`code\` \`\`\`blk\`\`\` \*em\* \_u\_ \[l\] \{c\} \~s\~ \<script\> p\|q \#hdr"
    assert escape_markdown(raw) == expected

    # Literal backslash immediately followed by asterisk must escape each once.
    assert escape_markdown(r"\*") == r"\\\*"


def test_escape_markdown_links_images_urls_and_emails():
    assert escape_markdown("[Click](https://evil.com)") == r"\[Click\](https\://evil.com)"
    assert escape_markdown("![img](https://evil.com/x.png)") == r"!\[img\](https\://evil.com/x.png)"
    assert escape_markdown("See https://a.com and http://b.com") == r"See https\://a.com and http\://b.com"
    assert escape_markdown("Visit ftp://f.com or file:///etc/passwd") == r"Visit ftp\://f.com or file\:///etc/passwd"
    assert escape_markdown("Go to www.example.com") == r"Go to www\.example.com"
    assert escape_markdown("Mail user@example.com") == r"Mail user\@example.com"

    # Normal colons, periods, and @handles stay verbatim.
    assert escape_markdown("Breaking: TCS beat.") == "Breaking: TCS beat."
    assert escape_markdown("Follow @NSEIndia today") == "Follow @NSEIndia today"


def test_escape_markdown_collapses_control_chars_and_newlines():
    assert escape_markdown("Line1\n# Fake\r\n> Quote\t\x1b[31mEnd") == r"Line1 \# Fake \> Quote \[31mEnd"


def test_escape_markdown_leading_markers_and_horizontal_rule():
    assert escape_markdown("- item") == r"\- item"
    assert escape_markdown("+ item") == r"\+ item"
    assert escape_markdown("1. item") == r"1\. item"
    assert escape_markdown("---") == r"\---"
    assert escape_markdown("-----") == r"\-----"
    assert escape_markdown("mid-sentence 1.5 gain + 2") == "mid-sentence 1.5 gain + 2"


def test_escape_markdown_preserves_punctuation_and_handles_dollars():
    normal = "Infosys (INFY) beats Q3: +5.2%, \u20b91,200 cr ($145M), \u20ac40M; rally!"
    assert escape_markdown(normal) == normal
    assert escape_markdown("TCS wins $50M deal") == "TCS wins $50M deal"
    assert escape_markdown("Profit $x+y$ vs $z$") == r"Profit \$x+y\$ vs \$z\$"
    assert escape_markdown("$$a+b$$") == r"\$\$a+b\$\$"


def test_render_news_cards_escapes_markdown_and_keeps_csv_raw():
    raw_title = "[Click](https://evil.com) *bold* <script>alert(1)</script> $x$ $y$"
    raw_publisher = "Bad_Pub|www.evil.com"
    raw_category = "#Cat\n> sub"
    raw_source = "TICK*1"
    raw_summary = "Check `code` and ![x](https://img.evil/a.png) or mail a@b.com"
    valid_link = "https://finance.yahoo.com/news/story.html"

    articles = [
        {
            "title": raw_title,
            "link": valid_link,
            "publisher": raw_publisher,
            "published_at": "2026-12-31 09:00 UTC",
            "category": raw_category,
            "source_ticker": raw_source,
            "tone": "Neutral",
            "summary": raw_summary,
        }
    ]
    with patch("quantv2.ui.views.news.st") as mock_st:
        mock_st.columns.side_effect = lambda spec, *a, **kw: [
            MagicMock() for _ in range(len(spec) if isinstance(spec, (list, tuple)) else int(spec))
        ]
        render_news_cards(articles)

    # Headline uses st.markdown without unsafe_allow_html and wraps escaped title in bold.
    safe_md_calls = [
        call.args[0]
        for call in mock_st.markdown.call_args_list
        if not call.kwargs.get("unsafe_allow_html")
    ]
    assert safe_md_calls == [f"**{escape_markdown(raw_title)}**"]
    assert r"\[Click\]" in safe_md_calls[0]
    assert r"https\://evil.com" in safe_md_calls[0]
    assert r"\<script\>" in safe_md_calls[0]
    assert r"\$x\$" in safe_md_calls[0]

    # Metadata caption escapes each component while keeping " | " as separator.
    caption_val = mock_st.caption.call_args.args[0]
    assert " | " in caption_val
    assert r"Bad\_Pub\|www\.evil.com" in caption_val
    assert r"\#Cat \> sub" in caption_val
    assert r"TICK\*1" in caption_val
    assert "Tone: Neutral" in caption_val

    # Summary uses escaped st.write text.
    write_val = mock_st.write.call_args.args[0]
    assert write_val == escape_markdown(raw_summary)
    assert r"\`code\`" in write_val
    assert r"!\[x\]" in write_val
    assert r"a\@b.com" in write_val

    # Only the validated external article link emits an anchor tag.
    html_calls = [
        call.args[0]
        for call in mock_st.markdown.call_args_list
        if call.kwargs.get("unsafe_allow_html") is True
    ]
    assert len(html_calls) == 1
    assert f'href="{valid_link}"' in html_calls[0]
    assert 'target="_blank"' in html_calls[0]
    assert 'rel="noopener noreferrer"' in html_calls[0]

    # CSV export retains raw text fields and validated link.
    csv_text = mock_st.download_button.call_args.kwargs["data"].decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert rows[0]["title"] == raw_title
    assert rows[0]["publisher"] == raw_publisher
    assert rows[0]["category"] == raw_category
    assert rows[0]["source_ticker"] == raw_source
    assert rows[0]["summary"] == raw_summary
    assert rows[0]["link"] == valid_link
