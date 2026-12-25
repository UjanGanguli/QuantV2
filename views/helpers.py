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
