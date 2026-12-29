# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Validation for URLs that arrive from external data providers.

Provider-supplied links are rendered as clickable anchors, so only plain
http(s) URLs with a real host are allowed through. Anything else -- an
unsafe scheme (``javascript:``, ``data:``, ``file:``), a protocol-relative
or malformed URL, embedded credentials, or control/whitespace characters
that browsers strip before parsing -- is rejected and the caller falls
back to plain text.
"""

from urllib.parse import urlparse

_ALLOWED_SCHEMES = ("http", "https")


def safe_external_url(url: object) -> str:
    """Return ``url`` unchanged when it is safe to render as a link, else ``""``.

    Legitimate publisher links (http or https, with a host) pass through
    exactly as supplied. URLs carrying credentials
    (``https://user:pass@host/...``) are rejected: they can disguise the
    real destination and leak the credentials to it.
    """
    if not isinstance(url, str):
        return ""
    candidate = url.strip()
    if not candidate:
        return ""
    # Browsers strip tabs/newlines and treat backslashes as slashes, so a
    # URL containing them can parse differently here than in the browser.
    if any(ch.isspace() or not ch.isprintable() for ch in candidate):
        return ""
    if "\\" in candidate:
        return ""
    try:
        parsed = urlparse(candidate)
        # Accessing .port raises ValueError for a malformed port.
        _ = parsed.port
    except ValueError:
        return ""
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        return ""
    if not parsed.hostname:
        return ""
    if parsed.username or parsed.password:
        return ""
    return candidate
