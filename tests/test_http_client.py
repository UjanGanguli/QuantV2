# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Offline tests for centralized outbound HTTP policy and safe request client."""

from __future__ import annotations

import logging
import socket
from dataclasses import dataclass
from unittest.mock import patch

import pytest
import requests

from quantv2.data import http_client
from quantv2.data.http_client import (
    PROVIDER_POLICIES,
    OutboundHTTPContentTypeError,
    OutboundHTTPPolicyError,
    OutboundHTTPRedirectError,
    OutboundHTTPSizeError,
    OutboundHTTPStatusError,
    OutboundHTTPTimeoutError,
    ProviderHTTPPolicy,
    fetch_safe,
    validate_outbound_url,
)


@dataclass
class _FakeResponse:
    status_code: int
    headers: dict[str, str]
    content: bytes = b""
    chunks: list[bytes] | None = None

    def iter_content(self, chunk_size: int = 8192):
        if self.chunks is not None:
            yield from self.chunks
        elif self.content:
            yield self.content


def test_provider_policies_require_https_and_explicit_timeouts():
    assert "yahoo_finance" in PROVIDER_POLICIES
    assert "nse_india" in PROVIDER_POLICIES
    assert "news_asset" in PROVIDER_POLICIES
    for policy in PROVIDER_POLICIES.values():
        assert policy.allowed_schemes == ("https",)
        assert policy.connect_timeout > 0
        assert policy.read_timeout > 0
        assert policy.max_redirects >= 1
        assert policy.max_bytes > 0


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://query1.finance.yahoo.com/v8/finance/chart/TCS.NS",
        "https://evil.example.com/data",
        "https://user:pass@query1.finance.yahoo.com/v8/finance/chart/TCS.NS",
        "https://127.0.0.1/admin",
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.1/internal",
        "https://localhost/secret",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://internal.local/api",
        "//query1.finance.yahoo.com/v8/finance/chart/TCS.NS",
        "https://query1.finance.yahoo.com/\npath",
    ],
)
def test_validate_outbound_url_rejects_unsafe_targets(bad_url):
    policy = PROVIDER_POLICIES["yahoo_finance"]
    with pytest.raises(OutboundHTTPPolicyError):
        validate_outbound_url(bad_url, policy, resolve_dns=False)


def test_validate_outbound_url_rejects_dns_resolving_to_private_ip():
    policy = PROVIDER_POLICIES["yahoo_finance"]
    fake_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.20.30.40", 0))]
    with patch("quantv2.data.http_client.socket.getaddrinfo", return_value=fake_addr):
        with pytest.raises(OutboundHTTPPolicyError, match="blocked IP"):
            validate_outbound_url("https://query1.finance.yahoo.com/v8/finance/chart/TCS.NS", policy)


def test_fetch_safe_succeeds_with_mocked_transport_and_logs_only_safe_fields(caplog):
    seen_calls: list[tuple[str, str, tuple[float, float]]] = []

    def fake_transport(method, url, *, timeout, headers=None):
        seen_calls.append((method, url, timeout))
        return _FakeResponse(
            status_code=200,
            headers={"Content-Type": "application/json; charset=utf-8"},
            content=b'{"ok": true}',
        )

    with caplog.at_level(logging.INFO, logger="quantv2.data.http_client"):
        resp = fetch_safe(
            "yahoo_finance",
            "https://query1.finance.yahoo.com/v8/finance/chart/TCS.NS?token=secret123",
            transport=fake_transport,
            resolve_dns=False,
        )

    assert resp.status_code == 200
    assert resp.content == b'{"ok": true}'
    assert resp.content_type == "application/json"
    assert seen_calls[0][2] == (5.0, 10.0)
    assert "secret123" not in caplog.text
    assert "provider=yahoo_finance" in caplog.text
    assert "status=200" in caplog.text


def test_fetch_safe_revalidates_redirects_and_enforces_cap():
    # Redirect to non-allowlisted host is rejected
    def bad_redirect_transport(method, url, *, timeout, headers=None):
        return _FakeResponse(
            status_code=302,
            headers={"Location": "https://evil.example.com/steal"},
        )

    with pytest.raises(OutboundHTTPPolicyError):
        fetch_safe(
            "yahoo_finance",
            "https://query1.finance.yahoo.com/v8/finance/chart/TCS.NS",
            transport=bad_redirect_transport,
            resolve_dns=False,
        )

    # Excess redirects are rejected
    def loop_redirect_transport(method, url, *, timeout, headers=None):
        return _FakeResponse(
            status_code=302,
            headers={"Location": "https://query2.finance.yahoo.com/next"},
        )

    with pytest.raises(OutboundHTTPRedirectError, match="max redirects"):
        fetch_safe(
            "yahoo_finance",
            "https://query1.finance.yahoo.com/start",
            transport=loop_redirect_transport,
            resolve_dns=False,
        )

    # Valid redirect within cap succeeds
    responses = iter(
        [
            _FakeResponse(status_code=301, headers={"Location": "https://query2.finance.yahoo.com/v8/ok"}),
            _FakeResponse(status_code=200, headers={"Content-Type": "application/json"}, content=b'{"v": 1}'),
        ]
    )
    resp = fetch_safe(
        "yahoo_finance",
        "https://query1.finance.yahoo.com/v8/start",
        transport=lambda *a, **kw: next(responses),
        resolve_dns=False,
    )
    assert resp.content == b'{"v": 1}'


def test_fetch_safe_rejects_oversized_and_wrong_content_type():
    small_policy = ProviderHTTPPolicy(
        name="test_small",
        allowed_hosts=("query1.finance.yahoo.com",),
        base_url="https://query1.finance.yahoo.com",
        max_bytes=16,
        expected_content_types=("application/json",),
    )

    with patch.dict(http_client.PROVIDER_POLICIES, {"test_small": small_policy}):
        # Wrong content type
        with pytest.raises(OutboundHTTPContentTypeError):
            fetch_safe(
                "test_small",
                transport=lambda *a, **kw: _FakeResponse(
                    status_code=200,
                    headers={"Content-Type": "text/html"},
                    content=b"<html></html>",
                ),
                resolve_dns=False,
            )

        # Oversized via Content-Length
        with pytest.raises(OutboundHTTPSizeError):
            fetch_safe(
                "test_small",
                transport=lambda *a, **kw: _FakeResponse(
                    status_code=200,
                    headers={"Content-Type": "application/json", "Content-Length": "999"},
                    content=b"{}",
                ),
                resolve_dns=False,
            )

        # Oversized via streamed chunks without Content-Length
        with pytest.raises(OutboundHTTPSizeError):
            fetch_safe(
                "test_small",
                transport=lambda *a, **kw: _FakeResponse(
                    status_code=200,
                    headers={"Content-Type": "application/json"},
                    chunks=[b"0123456789", b"0123456789"],
                ),
                resolve_dns=False,
            )


def test_fetch_safe_handles_timeout_and_http_error():
    def timeout_transport(*args, **kwargs):
        raise requests.Timeout("timed out")

    with pytest.raises(OutboundHTTPTimeoutError):
        fetch_safe("yahoo_finance", transport=timeout_transport, resolve_dns=False)

    def status_transport(*args, **kwargs):
        return _FakeResponse(status_code=503, headers={"Content-Type": "application/json"}, content=b"{}")

    with pytest.raises(OutboundHTTPStatusError, match="503"):
        fetch_safe("yahoo_finance", transport=status_transport, resolve_dns=False)


def test_default_transport_always_sets_verify_true_and_disables_redirects():
    with patch("quantv2.data.http_client.requests.request") as mock_req:
        mock_req.return_value = _FakeResponse(
            status_code=200,
            headers={"Content-Type": "application/json"},
            content=b"{}",
        )
        fetch_safe("yahoo_finance", resolve_dns=False)
        mock_req.assert_called_once()
        _, kwargs = mock_req.call_args
        assert kwargs["verify"] is True
        assert kwargs["allow_redirects"] is False
        assert kwargs["timeout"] == (5.0, 10.0)


def test_data_layer_fetch_safe_provider_bytes_fails_safely():
    import quantv2.data.data_layer as data_layer

    assert data_layer.fetch_safe_provider_bytes("yahoo_finance", "https://evil.example.com/bad") is None
    data = data_layer.fetch_safe_provider_bytes(
        "yahoo_finance",
        "https://query1.finance.yahoo.com/v8/finance/chart/TCS.NS",
        transport=lambda *a, **kw: _FakeResponse(
            status_code=200,
            headers={"Content-Type": "application/json"},
            content=b'{"chart": {}}',
        ),
    )
    assert data == b'{"chart": {}}'
