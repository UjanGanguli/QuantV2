# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Shared HTML/Markdown card rendering and validation helpers."""

import re
import unicodedata
from collections.abc import Mapping
from datetime import date, datetime, timezone
from html import escape
from typing import Optional

import pandas as pd

from quantv2.data.url_safety import safe_external_url

# Minimum trading days (~1 trading month) required for stable risk/return ratios.
MIN_TRADING_DAYS_WARNING = 20


def short_window_warning(
    trading_days: int,
    min_days: int = MIN_TRADING_DAYS_WARNING,
) -> str | None:
    """Return a gentle warning when a window has too few trading days, else None."""
    if trading_days < min_days:
        return (
            f"Selected window has only {trading_days} trading days "
            f"(recommended minimum: {min_days}). Performance ratios and risk "
            "metrics from short samples may be noisy."
        )
    return None


CSV_FORMULA_PREFIXES = ("=", "+", "@", "\t", "\r")


def sanitize_csv_cell(value: object) -> object:
    """Prefix formula-like string cells with a single quote while leaving numeric values untouched."""
    if isinstance(value, str) and value.startswith(CSV_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def dataframe_to_safe_csv_bytes(
    df: pd.DataFrame,
    *,
    index: bool = True,
    index_label: Optional[str] = None,
) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes with spreadsheet formula neutralization."""
    safe_df = df.copy()
    for col in safe_df.columns:
        dtype = safe_df[col].dtype
        if not pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_datetime64_any_dtype(dtype):
            safe_df[col] = safe_df[col].map(sanitize_csv_cell)
    if index and not pd.api.types.is_numeric_dtype(safe_df.index.dtype) and not pd.api.types.is_datetime64_any_dtype(safe_df.index.dtype):
        safe_df.index = safe_df.index.map(sanitize_csv_cell)
    return safe_df.to_csv(index=index, index_label=index_label).encode("utf-8")


def _extract_latest_date_str(data: object) -> Optional[str]:
    """Return ISO date string of the latest market bar from a DataFrame, dict, or date-like value."""
    if data is None:
        return None
    if isinstance(data, pd.DataFrame):
        if data.empty or len(data.index) == 0:
            return None
        try:
            max_ts = pd.Timestamp(data.index.max())
        except (TypeError, ValueError):
            return None
        return max_ts.strftime("%Y-%m-%d") if pd.notna(max_ts) else None
    if isinstance(data, Mapping):
        latest_ts: Optional[pd.Timestamp] = None
        for frame in data.values():
            if isinstance(frame, pd.DataFrame) and not frame.empty and len(frame.index) > 0:
                try:
                    ts = pd.Timestamp(frame.index.max())
                except (TypeError, ValueError):
                    continue
                if pd.notna(ts) and (latest_ts is None or ts > latest_ts):
                    latest_ts = ts
        return latest_ts.strftime("%Y-%m-%d") if latest_ts is not None else None
    if isinstance(data, datetime):
        return data.strftime("%Y-%m-%d")
    if isinstance(data, date):
        return data.isoformat()
    if isinstance(data, str) and data.strip():
        return data.strip()
    return None


def format_data_freshness(
    data: object = None,
    loaded_at: Optional[object] = None,
) -> str:
    """Format a concise data freshness caption with a plain fallback when unavailable."""
    parts: list[str] = []
    latest_bar = _extract_latest_date_str(data)
    if latest_bar:
        parts.append(f"Latest market bar: {latest_bar}")

    if isinstance(loaded_at, datetime):
        ts = loaded_at.astimezone(timezone.utc) if loaded_at.tzinfo else loaded_at.replace(tzinfo=timezone.utc)
        parts.append(f"Loaded: {ts.strftime('%Y-%m-%d %H:%M UTC')}")
    elif isinstance(loaded_at, str) and loaded_at.strip():
        parts.append(f"Loaded: {loaded_at.strip()}")

    if not parts:
        return "Data freshness: unavailable"
    return "Data freshness: " + " | ".join(parts)


def render_metric_card(label: str, value: str, css_class: str = "") -> str:
    """Render a styled metric card fragment for Streamlit markdown containers."""
    safe_label = escape(label)
    safe_value = escape(value)
    safe_class = escape(css_class, quote=True)
    return f"""
        <div class="metric-card">
            <div class="metric-label">{safe_label}</div>
            <div class="metric-value {safe_class}">{safe_value}</div>
        </div>
        """


FACTOR_TOOLTIPS: dict[str, str] = {
    "momentum": (
        "Grades trend strength using moving-average crossover spread and MACD momentum convergence."
    ),
    "mean_reversion": (
        "Grades oversold pullback opportunities using RSI depth and lower Bollinger Band (%B) confirmation."
    ),
    "volume": (
        "Grades unusual institutional participation when Volume Z-Score exceeds the 20-day average alongside positive returns."
    ),
    "signal_score": (
        "Weighted, regime- and quality-adjusted composite of Momentum, Mean Reversion, and Volume Breakout factor scores."
    ),
}


def get_print_friendly_css(enabled: bool) -> str:
    """Return print-friendly layout CSS when enabled, or empty string when disabled."""
    if not enabled:
        return ""
    return """
    <style>
        section[data-testid="stSidebar"],
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        .stDownloadButton,
        .no-print {
            display: none !important;
        }
        .stApp,
        .block-container {
            background: #ffffff !important;
            color: #111827 !important;
            max-width: 100% !important;
            padding-top: 1rem !important;
        }
        .metric-card,
        .explain-box,
        .explain-box-warn,
        .explain-box-purple {
            background: #ffffff !important;
            border: 1px solid #d1d5db !important;
            color: #111827 !important;
            break-inside: avoid;
        }
        .metric-label {
            color: #374151 !important;
        }
        .metric-value {
            color: #111827 !important;
        }
        [data-testid="stDataFrame"],
        .stDataFrame {
            overflow: visible !important;
        }
        @media print {
            [data-testid="stToggle"],
            .stButton,
            .stDownloadButton,
            section[data-testid="stSidebar"],
            header[data-testid="stHeader"],
            [data-testid="stToolbar"],
            footer {
                display: none !important;
            }
            .block-container {
                padding: 0 !important;
                margin: 0 !important;
            }
        }
    </style>
    """


def _has_url_scheme(value: str) -> bool:
    """Return True if ':' appears before any path, query, or fragment delimiter."""
    for ch in value:
        if ch == ":":
            return True
        if ch in "/?#":
            return False
    return False


def _validate_image_src(src: object) -> str:
    """Allow safe local relative paths or validated HTTPS URLs for image src attributes."""
    if not isinstance(src, str):
        return ""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in src):
        return ""
    stripped = src.strip()
    if not stripped or "\\" in stripped or any(ch.isspace() for ch in stripped):
        return ""
    if stripped.startswith("//") or _has_url_scheme(stripped):
        return safe_external_url(src)
    return stripped


def render_accessible_image(
    src: str,
    alt: str = "",
    *,
    decorative: bool = False,
    width: str | None = None,
) -> str:
    """Render an HTML image tag with explicit alt text or decorative aria-hidden attributes."""
    cleaned_alt = alt.strip()
    if not decorative and not cleaned_alt:
        raise ValueError("Informative images must provide non-empty alt text.")

    validated_src = _validate_image_src(src)
    if not validated_src:
        return "" if decorative else f"<span>{escape(cleaned_alt)}</span>"

    safe_src = escape(validated_src, quote=True)
    width_attr = f' width="{escape(width, quote=True)}"' if width else ""
    if decorative:
        return f'<img src="{safe_src}" alt="" aria-hidden="true"{width_attr}>'
    return f'<img src="{safe_src}" alt="{escape(cleaned_alt, quote=True)}"{width_attr}>'


def _relative_luminance(hex_color: str) -> float:
    """Compute WCAG 2.1 relative luminance for a 6-digit hex color."""
    cleaned = hex_color.lstrip("#")
    channels = [int(cleaned[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    linear = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
        for c in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """Return WCAG contrast ratio between two hex colors (1.0 to 21.0)."""
    l1 = _relative_luminance(fg_hex)
    l2 = _relative_luminance(bg_hex)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def count_active_holdings(weights: Mapping[str, float] | None) -> int:
    """Count portfolio holdings with a strictly positive final weight."""
    if not weights:
        return 0
    return sum(1 for weight in weights.values() if weight and weight > 0)


_SAFE_FILENAME_CHAR_RE = re.compile(r"[^A-Za-z0-9._-]+")
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(10)),
        *(f"LPT{i}" for i in range(10)),
    }
)


def _strip_control_chars(value: str) -> str:
    return "".join(
        ch
        for ch in value
        if ord(ch) >= 0x20 and ord(ch) != 0x7F and not unicodedata.category(ch).startswith("C")
    )


def _normalize_raw_filename(value: str, *, keep_ext_dot: bool = False) -> str:
    cleaned = _strip_control_chars(value)
    decomposed = unicodedata.normalize("NFKD", cleaned)
    ascii_folded = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    ascii_folded = ascii_folded.replace("/", "_").replace("\\", "_")
    sanitized = _SAFE_FILENAME_CHAR_RE.sub("_", ascii_folded)
    sanitized = re.sub(r"\.{2,}", ".", sanitized)
    sanitized = re.sub(r"_{2,}", "_", sanitized)
    if keep_ext_dot:
        return sanitized.strip(" ")
    return sanitized.strip("._- ")


def _split_filename_extension(
    cleaned: str,
    max_length: int,
    *,
    allow_empty_stem: bool = False,
) -> tuple[str, str]:
    parts = cleaned.split(".")
    if len(parts) <= 1:
        return cleaned, ""

    ext_parts: list[str] = []
    last = parts[-1]
    if re.fullmatch(r"[A-Za-z0-9]{1,16}", last):
        ext_parts.append(last)
        if (
            len(parts) > 2
            and len(last) <= 4
            and re.fullmatch(r"[A-Za-z0-9]{1,4}", parts[-2])
        ):
            ext_parts.insert(0, parts[-2])

    if not ext_parts:
        return cleaned, ""

    stem = ".".join(parts[: len(parts) - len(ext_parts)]).rstrip("._- ")
    ext = "." + ".".join(ext_parts)
    if (not stem and not allow_empty_stem) or len(ext) >= max_length:
        return cleaned, ""
    return stem, ext


def _neutralize_reserved(stem: str) -> str:
    head = stem.split(".", 1)[0].upper()
    if head in _WINDOWS_RESERVED_NAMES:
        return f"file_{stem}"
    return stem


def safe_filename(
    name: str | None,
    *,
    default: str = "export",
    max_length: int = 120,
) -> str:
    """Return a cross-platform safe export filename while keeping normal names readable."""
    if max_length < 1:
        raise ValueError("max_length must be positive")

    raw_text = name if isinstance(name, str) else ""
    fallback = _normalize_raw_filename(default if isinstance(default, str) else "") or "export"

    # Preserve extension when a non-empty stem was stripped down (e.g. non-Latin Unicode + .csv).
    raw_stripped = _strip_control_chars(raw_text).strip()
    if raw_stripped and not raw_stripped.startswith("."):
        preliminary = _normalize_raw_filename(raw_stripped, keep_ext_dot=True)
        pre_stem, pre_ext = _split_filename_extension(
            preliminary,
            max_length,
            allow_empty_stem=True,
        )
        if pre_ext and not pre_stem:
            fallback_stem, _ = _split_filename_extension(fallback, max_length)
            cleaned = f"{(fallback_stem or fallback)}{pre_ext}"
        else:
            cleaned = _normalize_raw_filename(raw_text)
    else:
        cleaned = _normalize_raw_filename(raw_text)

    if not cleaned:
        cleaned = fallback

    stem, ext = _split_filename_extension(cleaned, max_length)
    stem = _neutralize_reserved(stem)

    if ext:
        stem_budget = max(1, max_length - len(ext))
        truncated_stem = stem[:stem_budget].rstrip("._- ")
        if not truncated_stem:
            truncated_stem = "file"[:stem_budget]
        truncated_stem = _neutralize_reserved(truncated_stem)
        if len(truncated_stem) > stem_budget:
            truncated_stem = truncated_stem[:stem_budget].rstrip("._- ") or "f"
        candidate = f"{truncated_stem}{ext}"
    else:
        candidate = stem[:max_length].rstrip("._- ") or "export"[:max_length]

    candidate = re.sub(r"\.{2,}", ".", candidate).lstrip("._-")
    if not candidate:
        return "export"[:max_length]
    return candidate



def empty_filter_guidance(active_filters=None, item_label="stocks"):
    """Return guidance for an empty filtered result set."""
    filters = [
        str(value).strip()
        for value in (active_filters or [])
        if value is not None and str(value).strip()
    ]
    if not filters:
        return (
            f"No {item_label} matched the current filters. "
            "Try relaxing or clearing a filter, widening the date range, "
            "or resetting the filters to see results again."
        )
    return (
        f"No {item_label} matched the current filters "
        f"({', '.join(filters)}). "
        f"Try relaxing the {filters[0]} first, "
        "or clear the filters to see results again."
    )


_MD_CONTROL_RE = re.compile(r"([\\`*_\[\]{}~<>|#])")
_MD_LIST_MARKER_RE = re.compile(r"^([-+])(\s)")
_MD_ORDERED_LIST_RE = re.compile(r"^(\d+)\.(\s)")
_MD_HRULE_RE = re.compile(r"^---+$")
_MD_SCHEME_RE = re.compile(r"(?i)(https?|ftp|file)://")
_MD_WWW_RE = re.compile(r"(?i)\bwww\.")
_MD_EMAIL_RE = re.compile(r"(?<=[^\s@])@(?=[^\s@]+\.[^\s@]+)")


def escape_markdown(text: object) -> str:
    """Escape untrusted text for safe single-line display in Streamlit Markdown.

    Collapses CR, LF, and TAB into spaces, strips other ASCII control characters,
    escapes Markdown control punctuation, leading list/horizontal-rule markers,
    paired '$' LaTeX delimiters, and bare URL or email autolink triggers.
    Preserves normal punctuation (., ,, :, ;, (, ), ', ", !, ?, -, +, %, /, &),
    single currency symbols (such as a lone '$50M'), and '@handle' mentions.
    """
    if text is None:
        return ""
    cleaned = str(text).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned = "".join(ch for ch in cleaned if ord(ch) >= 0x20 and ord(ch) != 0x7F)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""

    escaped = _MD_CONTROL_RE.sub(r"\\\1", cleaned)
    if escaped.count("$") >= 2:
        escaped = escaped.replace("$", r"\$")
    escaped = _MD_LIST_MARKER_RE.sub(r"\\\1\2", escaped)
    escaped = _MD_ORDERED_LIST_RE.sub(r"\1\\.\2", escaped)
    escaped = _MD_HRULE_RE.sub(r"\\\g<0>", escaped)
    escaped = _MD_SCHEME_RE.sub(r"\1\\://", escaped)
    escaped = _MD_WWW_RE.sub(r"www\\.", escaped)
    escaped = _MD_EMAIL_RE.sub(r"\\@", escaped)
    return escaped
