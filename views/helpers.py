# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Shared HTML/Markdown card rendering and validation helpers."""

from collections.abc import Mapping
from html import escape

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


def render_accessible_image(
    src: str,
    alt: str = "",
    *,
    decorative: bool = False,
    width: str | None = None,
) -> str:
    """Render an HTML image tag with explicit alt text or decorative aria-hidden attributes."""
    safe_src = escape(src, quote=True)
    width_attr = f' width="{escape(width, quote=True)}"' if width else ""
    if decorative:
        return f'<img src="{safe_src}" alt="" aria-hidden="true"{width_attr}>'
    cleaned_alt = alt.strip()
    if not cleaned_alt:
        raise ValueError("Informative images must provide non-empty alt text.")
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
