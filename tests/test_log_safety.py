# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
from quantv2.data.data_layer import _safe_log_value

"""Offline tests for log injection prevention, secret redaction, and truncation."""

import logging

from quantv2.data.data_layer import _safe_log_value
from quantv2.core.log_safety import (
    REDACTED,
    TRUNCATION_MARKER,
    SecretRedactingFilter,
    get_safe_logger,
    safe_log_value,
)


def test_safe_log_value_removes_line_breaks_and_controls():
    value = _safe_log_value("ABC\r\nFORGED\x00\x1b[31m")
    assert "\r" not in value and "\n" not in value
    assert "\x00" not in value and "\x1b" not in value
    assert value.startswith("ABC??FORGED")


def test_safe_log_value_redacts_synthetic_secrets():
    raw = (
        "auth failed api_key=DEMO_KEY_12345 token=tok_synthetic_999 "
        "password=secretpass123 Authorization: Bearer abcdef123456 "
        "https://api.example.com/v1?api_key=XYZ987&ticker=TCS.NS "
        "sk-1234567890abcdef ghp_1234567890abcdef"
    )
    sanitized = safe_log_value(raw, max_length=500)
    for secret in (
        "DEMO_KEY_12345",
        "tok_synthetic_999",
        "secretpass123",
        "abcdef123456",
        "XYZ987",
        "sk-1234567890abcdef",
        "ghp_1234567890abcdef",
    ):
        assert secret not in sanitized
    assert REDACTED in sanitized
    assert "TCS.NS" in sanitized


def test_safe_log_value_truncates_oversized_messages():
    oversized = "upstream-error-" + ("x" * 500)
    sanitized = safe_log_value(oversized, max_length=80)
    assert len(sanitized) == 80
    assert sanitized.endswith(TRUNCATION_MARKER)


def test_secret_redacting_filter_sanitizes_log_records(caplog):
    logger = get_safe_logger("test.log_safety.filter")
    assert sum(isinstance(f, SecretRedactingFilter) for f in logger.filters) == 1
    logger_again = get_safe_logger("test.log_safety.filter")
    assert sum(isinstance(f, SecretRedactingFilter) for f in logger_again.filters) == 1

    with caplog.at_level(logging.WARNING, logger="test.log_safety.filter"):
        logger.warning(
            "Fetch failed for %s: %s",
            "TCS.NS\nINFO forged",
            "token=synthetic_secret_val " + ("y" * 400),
        )

    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert "\n" not in msg
    assert "synthetic_secret_val" not in msg
    assert REDACTED in msg
    assert TRUNCATION_MARKER in msg
