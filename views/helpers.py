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
