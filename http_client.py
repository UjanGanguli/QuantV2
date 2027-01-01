# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Centralized outbound HTTP policy and safe request client."""

from __future__ import annotations

import ipaddress
import logging
import socket
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional
from urllib.parse import urljoin, urlsplit

import requests

logger = logging.getLogger(__name__)

_BLOCKED_HOSTNAMES = frozenset({"localhost", "metadata.google.internal", "metadata.goog"})
_BLOCKED_SUFFIXES = (".local", ".internal", ".localhost")
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


class OutboundHTTPError(RuntimeError):
    """Base error for outbound HTTP policy and transport failures."""


class OutboundHTTPPolicyError(OutboundHTTPError):
    """Raised when a URL violates scheme, host allowlist, or IP policy."""


class OutboundHTTPRedirectError(OutboundHTTPError):
    """Raised when redirects exceed the configured cap or lack a valid target."""


class OutboundHTTPTimeoutError(OutboundHTTPError):
    """Raised when a request exceeds connect or read timeout."""


class OutboundHTTPSizeError(OutboundHTTPError):
    """Raised when a response exceeds the configured byte limit."""


class OutboundHTTPContentTypeError(OutboundHTTPError):
    """Raised when a response Content-Type is not in the expected set."""


class OutboundHTTPStatusError(OutboundHTTPError):
    """Raised when a response returns a non-2xx HTTP status."""


class OutboundHTTPTransportError(OutboundHTTPError):
    """Raised when the underlying transport or TLS handshake fails."""


@dataclass(frozen=True)
class ProviderHTTPPolicy:
    """Immutable outbound HTTP policy for a named external provider."""

    name: str
    allowed_hosts: tuple[str, ...]
    base_url: str = ""
    allowed_schemes: tuple[str, ...] = ("https",)
    connect_timeout: float = 5.0
    read_timeout: float = 10.0
    max_redirects: int = 3
    max_bytes: int = 2 * 1024 * 1024
    expected_content_types: tuple[str, ...] = ("application/json", "text/plain")


@dataclass(frozen=True)
class OutboundHTTPResponse:
    """Validated response returned by the outbound HTTP client."""

    provider: str
    status_code: int
    content_type: str
    content: bytes
    elapsed_ms: float


PROVIDER_POLICIES: dict[str, ProviderHTTPPolicy] = {
    "yahoo_finance": ProviderHTTPPolicy(
        name="yahoo_finance",
        allowed_hosts=(
            "query1.finance.yahoo.com",
            "query2.finance.yahoo.com",
            "fc.yahoo.com",
            "finance.yahoo.com",
        ),
        base_url="https://query1.finance.yahoo.com",
        expected_content_types=("application/json", "text/html", "text/plain"),
    ),
    "nse_india": ProviderHTTPPolicy(
        name="nse_india",
        allowed_hosts=("www.nseindia.com", "nsearchives.nseindia.com"),
        base_url="https://www.nseindia.com",
        expected_content_types=("application/json", "text/csv", "application/octet-stream"),
    ),
    "news_asset": ProviderHTTPPolicy(
        name="news_asset",
        allowed_hosts=("finance.yahoo.com", "s.yimg.com"),
        base_url="https://finance.yahoo.com",
        expected_content_types=("application/json", "text/html", "image/png", "image/jpeg", "image/webp"),
    ),
}


def get_provider_policy(provider: str) -> ProviderHTTPPolicy:
    """Return the configured policy for a provider or raise OutboundHTTPPolicyError."""
    policy = PROVIDER_POLICIES.get(provider)
    if policy is None:
        raise OutboundHTTPPolicyError(f"Unknown outbound HTTP provider: {provider!r}")
    return policy


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP address is private, loopback, link-local, or otherwise non-public."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def _check_hostname_ip_safety(hostname: str, resolve_dns: bool = True) -> None:
    """Reject internal hostnames, non-public IP literals, and DNS results pointing to private IPs."""
    lower_host = hostname.lower().rstrip(".")
    if lower_host in _BLOCKED_HOSTNAMES or lower_host.endswith(_BLOCKED_SUFFIXES):
        raise OutboundHTTPPolicyError(f"Blocked internal hostname: {hostname!r}")

    try:
        ip_literal = ipaddress.ip_address(lower_host)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_disallowed_ip(ip_literal):
            raise OutboundHTTPPolicyError(f"Blocked non-public IP destination: {hostname!r}")
        return

    if not resolve_dns:
        return

    try:
        addr_info = socket.getaddrinfo(lower_host, None, type=socket.SOCK_STREAM)
    except OSError:
        return

    for entry in addr_info:
        sockaddr = entry[4]
        if not sockaddr:
            continue
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            resolved_ip = ipaddress.ip_address(raw_ip)
        except ValueError:
            continue
        if _is_disallowed_ip(resolved_ip):
            raise OutboundHTTPPolicyError(f"Hostname {hostname!r} resolved to blocked IP {raw_ip!r}")


def validate_outbound_url(url: object, policy: ProviderHTTPPolicy, *, resolve_dns: bool = True) -> str:
    """Validate an outbound URL against scheme, host allowlist, and IP safety rules."""
    if not isinstance(url, str):
        raise OutboundHTTPPolicyError("Outbound URL must be a string.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise OutboundHTTPPolicyError("Outbound URL contains control characters.")

    candidate = url.strip()
    if not candidate or candidate.startswith("//") or "\\" in candidate:
        raise OutboundHTTPPolicyError("Outbound URL has invalid format.")
    if any(ch.isspace() for ch in candidate):
        raise OutboundHTTPPolicyError("Outbound URL contains whitespace.")

    try:
        parsed = urlsplit(candidate)
    except ValueError as exc:
        raise OutboundHTTPPolicyError("Outbound URL could not be parsed.") from exc

    scheme = parsed.scheme.lower()
    if scheme not in tuple(s.lower() for s in policy.allowed_schemes):
        raise OutboundHTTPPolicyError(f"Disallowed URL scheme {scheme!r} for provider {policy.name}.")

    if not parsed.netloc or parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise OutboundHTTPPolicyError("Outbound URL must not contain credentials or empty authority.")

    try:
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise OutboundHTTPPolicyError("Outbound URL has invalid host or port.") from exc

    if not hostname:
        raise OutboundHTTPPolicyError("Outbound URL is missing a hostname.")
    if port is not None and not (1 <= port <= 65535):
        raise OutboundHTTPPolicyError("Outbound URL port is out of range.")

    _check_hostname_ip_safety(hostname, resolve_dns=resolve_dns)

    allowed_hosts = {h.lower() for h in policy.allowed_hosts}
    if hostname.lower() not in allowed_hosts:
        raise OutboundHTTPPolicyError(
            f"Host {hostname!r} is not allowlisted for provider {policy.name}."
        )

    return candidate


def _default_transport(
    method: str,
    url: str,
    *,
    timeout: tuple[float, float],
    headers: Optional[dict[str, str]] = None,
) -> requests.Response:
    """Execute an HTTP request with TLS verification always enabled and redirects disabled."""
    return requests.request(
        method=method,
        url=url,
        timeout=timeout,
        headers=headers,
        allow_redirects=False,
        verify=True,
        stream=True,
    )


def _extract_content_type(headers: Any) -> str:
    """Return normalized MIME type (without parameters) from response headers."""
    if headers is None:
        return ""
    raw = headers.get("Content-Type") or headers.get("content-type") or ""
    return str(raw).split(";", 1)[0].strip().lower()


def _read_bounded_body(response: Any, max_bytes: int) -> bytes:
    """Read response body up to max_bytes, raising OutboundHTTPSizeError if exceeded."""
    headers = getattr(response, "headers", None)
    if headers is not None:
        raw_len = headers.get("Content-Length") or headers.get("content-length")
        if raw_len is not None:
            try:
                declared_len = int(raw_len)
            except (TypeError, ValueError):
                declared_len = -1
            if declared_len > max_bytes:
                raise OutboundHTTPSizeError(
                    f"Declared Content-Length {declared_len} exceeds limit {max_bytes} bytes."
                )

    chunks: list[bytes] = []
    total = 0
    iter_content = getattr(response, "iter_content", None)
    if callable(iter_content):
        for chunk in iter_content(chunk_size=8192):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise OutboundHTTPSizeError(f"Response body exceeded limit of {max_bytes} bytes.")
            chunks.append(chunk)
        return b"".join(chunks)

    raw_content = getattr(response, "content", b"")
    if isinstance(raw_content, str):
        raw_bytes = raw_content.encode("utf-8")
    else:
        raw_bytes = bytes(raw_content or b"")
    if len(raw_bytes) > max_bytes:
        raise OutboundHTTPSizeError(f"Response body exceeded limit of {max_bytes} bytes.")
    return raw_bytes


def fetch_safe(
    provider: str,
    url: Optional[str] = None,
    *,
    method: str = "GET",
    headers: Optional[dict[str, str]] = None,
    expected_content_types: Optional[Iterable[str]] = None,
    transport: Optional[Callable[..., Any]] = None,
    resolve_dns: bool = True,
) -> OutboundHTTPResponse:
    """Perform an outbound HTTP request enforcing provider policy, redirects, timeouts, size, and content-type."""
    policy = get_provider_policy(provider)
    target_url = url if url is not None else policy.base_url
    current_url = validate_outbound_url(target_url, policy, resolve_dns=resolve_dns)

    exec_transport = transport if transport is not None else _default_transport
    allowed_types = tuple(
        ct.strip().lower()
        for ct in (expected_content_types if expected_content_types is not None else policy.expected_content_types)
        if ct and ct.strip()
    )

    started = time.monotonic()
    redirects_followed = 0

    while True:
        try:
            resp = exec_transport(
                method,
                current_url,
                timeout=(policy.connect_timeout, policy.read_timeout),
                headers=headers,
            )
        except requests.Timeout as exc:
            elapsed_ms = (time.monotonic() - started) * 1000.0
            logger.warning("Outbound HTTP timeout provider=%s elapsed_ms=%.1f", policy.name, elapsed_ms)
            raise OutboundHTTPTimeoutError(f"Request to {policy.name} timed out.") from exc
        except requests.RequestException as exc:
            elapsed_ms = (time.monotonic() - started) * 1000.0
            logger.warning("Outbound HTTP transport error provider=%s elapsed_ms=%.1f", policy.name, elapsed_ms)
            raise OutboundHTTPTransportError(f"Transport error for {policy.name}.") from exc

        status_code = int(getattr(resp, "status_code", 0))
        resp_headers = getattr(resp, "headers", None) or {}

        if status_code in _REDIRECT_STATUSES:
            redirects_followed += 1
            if redirects_followed > policy.max_redirects:
                raise OutboundHTTPRedirectError(
                    f"Exceeded max redirects ({policy.max_redirects}) for provider {policy.name}."
                )
            location = resp_headers.get("Location") or resp_headers.get("location")
            if not isinstance(location, str) or not location.strip():
                raise OutboundHTTPRedirectError(f"Redirect response from {policy.name} missing Location header.")
            next_url = urljoin(current_url, location.strip())
            current_url = validate_outbound_url(next_url, policy, resolve_dns=resolve_dns)
            continue

        elapsed_ms = (time.monotonic() - started) * 1000.0
        logger.info("Outbound HTTP completed provider=%s status=%d elapsed_ms=%.1f", policy.name, status_code, elapsed_ms)

        if not (200 <= status_code < 300):
            raise OutboundHTTPStatusError(f"Provider {policy.name} returned HTTP {status_code}.")

        content_type = _extract_content_type(resp_headers)
        if allowed_types and content_type not in allowed_types:
            raise OutboundHTTPContentTypeError(
                f"Unexpected Content-Type {content_type!r} from {policy.name}; expected {allowed_types}."
            )

        body = _read_bounded_body(resp, policy.max_bytes)
        return OutboundHTTPResponse(
            provider=policy.name,
            status_code=status_code,
            content_type=content_type,
            content=body,
            elapsed_ms=elapsed_ms,
        )
