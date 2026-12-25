# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Shared HTML/Markdown card rendering helpers."""

from html import escape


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
