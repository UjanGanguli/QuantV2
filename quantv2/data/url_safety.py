# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Zero-dependency validation helpers for external URLs."""

from __future__ import annotations

from urllib.parse import urlsplit


def safe_external_url(url: object) -> str:
    """Return a trimmed HTTPS URL if it is safe for external links, else empty string.

    Rejects non-strings, ASCII control characters, internal whitespace, backslashes,
    protocol-relative URLs, non-HTTPS schemes, credentials or '@' in the authority,
    missing hostnames, and invalid or out-of-range ports.
    """
    if not isinstance(url, str):
        return ""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        return ""

    candidate = url.strip()
    if not candidate or candidate.startswith("//") or "\\" in candidate:
        return ""
    if any(ch.isspace() for ch in candidate):
        return ""

    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return ""

    if parsed.scheme.lower() != "https" or not parsed.netloc:
        return ""
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return ""

    try:
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return ""

    if not hostname:
        return ""
    if port is not None and not (1 <= port <= 65535):
        return ""

    return candidate
