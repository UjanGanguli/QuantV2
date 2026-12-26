# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Shared HTML/Markdown card rendering helpers."""

from collections.abc import Mapping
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

  
  def count_active_holdings(weights: Mapping[str, float] | None) -> int:
    """Count portfolio holdings with a strictly positive final weight."""
    if not weights:
        return 0
    return sum(1 for weight in weights.values() if weight and weight > 0)
