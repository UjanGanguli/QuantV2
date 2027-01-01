# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Centralized log sanitization and secret redaction utilities."""

import logging
import re

DEFAULT_MAX_LOG_LENGTH = 300
TRUNCATION_MARKER = "...[truncated]"
REDACTED = "[REDACTED]"

_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|apikey|token|access[_-]?token|refresh[_-]?token|"
    r"secret|password|passwd|pwd|client[_-]?secret|authorization)\b"
    r"(\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s,;&]+)"
)
_AUTH_SCHEME_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9\-._~+/]+=*")
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:api_key|apikey|token|access_token|secret|password|key)=)([^&\s]+)"
)
_TOKEN_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9]{12,}|gh[pousr]_[A-Za-z0-9]{12,}|AKIA[0-9A-Z]{16})\b"
)


def _strip_control_chars(text: str) -> str:
    single_line = text.replace("\r", "?").replace("\n", "?")
    return "".join(ch if ch.isprintable() else "?" for ch in single_line)


def redact_secrets(text: str) -> str:
    """Mask token, key, password, and authorization-like patterns in text."""
    masked = _AUTH_SCHEME_RE.sub(rf"\1 {REDACTED}", text)
    masked = _KV_SECRET_RE.sub(rf"\1\2{REDACTED}", masked)
    masked = _QUERY_SECRET_RE.sub(rf"\1{REDACTED}", masked)
    masked = _TOKEN_PREFIX_RE.sub(REDACTED, masked)
    return masked


def safe_log_value(
    value: object,
    max_length: int = DEFAULT_MAX_LOG_LENGTH,
) -> str:
    """Return a single-line, secret-redacted, bounded log-safe string."""
    cleaned = redact_secrets(_strip_control_chars(str(value)))
    if max_length > 0 and len(cleaned) > max_length:
        if max_length > len(TRUNCATION_MARKER):
            return cleaned[: max_length - len(TRUNCATION_MARKER)] + TRUNCATION_MARKER
        return cleaned[:max_length]
    return cleaned


class SecretRedactingFilter(logging.Filter):
    """Logging filter that neutralizes log injection and redacts secrets."""

    def __init__(self, max_length: int = DEFAULT_MAX_LOG_LENGTH) -> None:
        super().__init__()
        self.max_length = max_length

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = safe_log_value(record.msg, max_length=self.max_length)
        if isinstance(record.args, tuple):
            record.args = tuple(
                arg
                if isinstance(arg, (int, float)) and not isinstance(arg, bool)
                else safe_log_value(arg, max_length=self.max_length)
                for arg in record.args
            )
        elif isinstance(record.args, dict):
            record.args = {
                k: (
                    v
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                    else safe_log_value(v, max_length=self.max_length)
                )
                for k, v in record.args.items()
            }
        return True


def get_safe_logger(name: str, max_length: int = DEFAULT_MAX_LOG_LENGTH) -> logging.Logger:
    """Return a logger configured with a single SecretRedactingFilter."""
    log = logging.getLogger(name)
    if not any(isinstance(flt, SecretRedactingFilter) for flt in log.filters):
        log.addFilter(SecretRedactingFilter(max_length=max_length))
    return log
