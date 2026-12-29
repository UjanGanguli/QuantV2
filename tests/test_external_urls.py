# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Tests for provider-supplied URL validation (issue #111)."""

import pytest

from data_layer import _safe_http_url
from external_urls import safe_external_url


@pytest.mark.parametrize(
    "url",
    [
        "https://www.moneycontrol.com/news/business/markets/story.html",
        "http://example.com/story?id=1#top",
        "https://sub.publisher.example.co.in:8443/a/b",
        "  https://example.com/padded  ",
    ],
)
def test_legitimate_publisher_links_pass_unchanged(url):
    assert safe_external_url(url) == url.strip()


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "JaVaScRiPt:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "file:///etc/passwd",
        "//evil.example/story",
        "/relative/story",
        "www.example.com/story",
        "https://",
        "https:///path-only",
        "https://user:secret@example.com/story",
        "https://user@example.com/story",
        "https://example.com:badport/story",
        "https://exa mple.com/story",
        "https://example.com/sto\try",
        "https:\\\\evil.example\\story",
        "",
        "   ",
        None,
        42,
        {"url": "https://example.com"},
    ],
)
def test_unsafe_or_malformed_urls_are_rejected(url):
    assert safe_external_url(url) == ""


def test_data_layer_uses_the_same_validation():
    assert _safe_http_url("https://example.com/story") == "https://example.com/story"
    assert _safe_http_url("javascript:alert(1)") == ""
    assert _safe_http_url("https://user:secret@example.com/story") == ""
