# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Shared HTML/Markdown card rendering and validation helpers."""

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
