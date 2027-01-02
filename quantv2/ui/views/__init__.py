# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Shared UI helpers and view entrypoints for QuantEngine v2."""

from .cross_sectional import handle_cross_sectional_mode
from .glossary import handle_finance_glossary_mode
from .helpers import (
    FACTOR_TOOLTIPS,
    contrast_ratio,
    count_active_holdings,
    escape_markdown,
    get_print_friendly_css,
    render_accessible_image,
    render_metric_card,
    safe_external_url,
    safe_filename,
)
from .news import handle_market_news_mode, render_news_cards
from .single_stock import handle_single_stock_mode
from .stress_scenarios import render_stress_scenario_panel

__all__ = [
    "FACTOR_TOOLTIPS",
    "contrast_ratio",
    "count_active_holdings",
    "escape_markdown",
    "get_print_friendly_css",
    "handle_cross_sectional_mode",
    "handle_finance_glossary_mode",
    "handle_market_news_mode",
    "handle_single_stock_mode",
    "render_accessible_image",
    "render_metric_card",
    "render_news_cards",
    "render_stress_scenario_panel",
    "safe_external_url",
    "safe_filename",
]
