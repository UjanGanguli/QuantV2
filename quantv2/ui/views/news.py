# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Stock market and category news views for QuantEngine v2."""

import re
from datetime import datetime, timezone
from html import escape
from typing import List, Optional

import pandas as pd
import streamlit as st

from quantv2.data.data_layer import (
    NEWS_CATEGORIES,
    fetch_category_news,
    fetch_ticker_news,
)
from quantv2.core.quant_engine import STOCK_UNIVERSE, normalize_nse_ticker
from quantv2.ui.views.helpers import (
    dataframe_to_safe_csv_bytes,
    empty_filter_guidance,
    escape_markdown,
    render_metric_card,
    safe_external_url,
    safe_filename,
)

_POSITIVE_TERMS = {
    "rally", "rallies", "surge", "surges", "gain", "gains", "beat", "beats",
    "upgrade", "upgrades", "record", "growth", "profit", "profits", "bullish",
    "strong", "outperform", "boom", "rebound", "inflows", "jump", "jumps",
    "dividend", "buyback", "expansion", "approval",
}
_NEGATIVE_TERMS = {
    "fall", "falls", "drop", "drops", "slump", "slumps", "loss", "losses",
    "cut", "cuts", "downgrade", "downgrades", "crisis", "warn", "warns",
    "decline", "declines", "bearish", "weak", "crash", "outflows", "risk",
    "penalty", "default", "probe", "layoff", "slowdown",
}


# Ambiguous terms require directional market-related phrasing rather than a
# bare word match (e.g. court order, page margin, or Miss India).
_POSITIVE_CONTEXT_TERMS = {
    "order": re.compile(
        r"\b(?:(?:wins?|won|secures?|secured|bags?|bagged|lands?|landed)\s+"
        r"(?:(?:a|an|the|new|major|large|export|contract|firm)\s+){0,4}orders?"
        r"|order\s+book\s+(?:grows?|expands?|improves?))\b"
    ),
    "margin": re.compile(
        r"\b(?:margins?\s+(?:improves?|improved|expands?|expanded|widens?|widened)"
        r"|(?:improving|expanding|widening)\s+(?:(?:operating|profit|gross|net)\s+)?margins?)\b"
    ),
}
_NEGATIVE_CONTEXT_TERMS = {
    "miss": re.compile(
        r"\b(?:earnings|revenue|sales|profit|profits|eps|results)\s+"
        r"(?:(?:estimates?|targets?|expectations?)\s+)?(?:miss|misses|missed)\b"
    ),
}


def classify_headline_tone(title: str, summary: str = "") -> str:
    """Classify headline tone as Positive, Negative, or Neutral using financial keywords."""
    text = f"{title} {summary}".lower()
    tokens = set(re.findall(r"[a-z]+", text))
    pos_matches = tokens & _POSITIVE_TERMS
    neg_matches = tokens & _NEGATIVE_TERMS
    # Match title and summary separately so phrases cannot span fields.
    fields = (title.lower(), summary.lower())
    pos_matches.update(term for term, pattern in _POSITIVE_CONTEXT_TERMS.items() if any(
        pattern.search(field) for field in fields
    ))
    neg_matches.update(term for term, pattern in _NEGATIVE_CONTEXT_TERMS.items() if any(
        pattern.search(field) for field in fields
    ))
    pos_hits = len(pos_matches)
    neg_hits = len(neg_matches)
    if pos_hits > neg_hits:
        return "Positive"
    if neg_hits > pos_hits:
        return "Negative"
    return "Neutral"


def _format_source_label(source_ticker: str) -> str:
    clean = source_ticker.replace(".NS", "")
    return STOCK_UNIVERSE.get(source_ticker, clean)


def render_news_cards(
    articles: List[dict],
    empty_message: str = empty_filter_guidance(item_label="articles"),
    csv_filename: str = "market_news.csv",
) -> None:
    """Render normalized market news items with safe external links and CSV export."""
    if not articles:
        st.info(empty_message)
        return

    for item in articles:
        tone = item.get("tone") or classify_headline_tone(item.get("title", ""), item.get("summary", ""))
        with st.container(border=True):
            header_col, link_col = st.columns([5, 1])
            with header_col:
                safe_title = escape_markdown(item.get("title", ""))
                if safe_title:
                    st.markdown(f"**{safe_title}**")
                source_name = _format_source_label(item.get("source_ticker", ""))
                safe_tone = escape_markdown(tone)
                meta_parts = [
                    escape_markdown(item.get("publisher", "Yahoo Finance")),
                    escape_markdown(item.get("published_at", "Recent")),
                    escape_markdown(item.get("category", "Market News")),
                    escape_markdown(source_name),
                    f"Tone: {safe_tone}" if safe_tone else "",
                ]
                st.caption(" | ".join(p for p in meta_parts if p))
                summary = escape_markdown(item.get("summary", ""))
                if summary:
                    st.write(summary)
            with link_col:
                raw_link = item.get("link", "")
                safe_url = safe_external_url(raw_link)
                if safe_url:
                    safe_href = escape(safe_url, quote=True)
                    st.markdown(
                        f'<a href="{safe_href}" target="_blank" rel="noopener noreferrer" '
                        'style="display:block; text-align:center; padding:0.45rem 0.75rem; '
                        'border:1px solid #5b7fff; border-radius:0.5rem; color:#e8e8ef; '
                        'background:rgba(91,127,255,0.12); text-decoration:none; '
                        'font-size:0.9rem; font-weight:500;">Read</a>',
                        unsafe_allow_html=True,
                    )
                elif raw_link:
                    st.caption("Link unavailable")

    export_rows = [
        {
            "title": a.get("title", ""),
            "tone": a.get("tone") or classify_headline_tone(a.get("title", ""), a.get("summary", "")),
            "category": a.get("category", ""),
            "publisher": a.get("publisher", ""),
            "published_at": a.get("published_at", ""),
            "source_ticker": a.get("source_ticker", ""),
            "link": safe_external_url(a.get("link", "")),
            "summary": a.get("summary", ""),
        }
        for a in articles
    ]
    export_df = pd.DataFrame(export_rows)
    st.download_button(
        "Download News Feed CSV",
        data=dataframe_to_safe_csv_bytes(export_df, index=False),
        file_name=safe_filename(csv_filename, default="quantengine_market_news.csv"),
        mime="text/csv",
    )


ALL_SOURCES_OPTION = "All Sources"

DEFAULT_NEWS_FILTERS = {
    "w_news_category": "India Equities & Indices",
    "w_news_category_pills": "India Equities & Indices",
    "w_news_recency": "All",
    "w_news_tickers": "",
    "w_news_keyword": "",
    "w_news_source": ALL_SOURCES_OPTION,
    "w_news_limit": 20,
}


def get_news_sources(articles: List[dict]) -> List[str]:
    """Build sorted publisher source choices from loaded articles, prefixed by All Sources."""
    publishers = sorted(
        {str(a.get("publisher") or "").strip() for a in articles if str(a.get("publisher") or "").strip()}
    )
    return [ALL_SOURCES_OPTION] + publishers


def filter_news_by_source(articles: List[dict], selected_source: str) -> List[dict]:
    """Filter news articles to a specific publisher source while preserving order."""
    if not selected_source or selected_source == ALL_SOURCES_OPTION:
        return list(articles)
    return [a for a in articles if str(a.get("publisher") or "").strip() == selected_source]


def reset_news_filters() -> None:
    """Restore Market News search text and filter selections to defaults."""
    for key, default_val in DEFAULT_NEWS_FILTERS.items():
        st.session_state[key] = default_val


def _on_news_pills_change() -> None:
    chosen = st.session_state.get("w_news_category_pills")
    if chosen:
        st.session_state["w_news_category"] = chosen


def handle_market_news_mode(
    category: str = "India Equities & Indices",
    custom_tickers_raw: str = "",
    keyword_query: str = "",
    max_articles: int = 20,
    recency: str = "All",
) -> None:
    """Render the dedicated Stock Market & Category News section."""
    st.markdown('<div class="section-title">Stock Market & Category News</div>', unsafe_allow_html=True)

    cat_options = ["India Equities & Indices", "All Categories"] + [
        k for k in NEWS_CATEGORIES.keys() if k != "India Equities & Indices"
    ]
    if "w_news_category_pills" not in st.session_state or st.session_state["w_news_category_pills"] != category:
        st.session_state["w_news_category_pills"] = category if category in cat_options else cat_options[0]

    pill_col, reset_col = st.columns([5, 1])
    with pill_col:
        selected_pill = st.radio(
            "Category Quick Switch",
            options=cat_options,
            horizontal=True,
            key="w_news_category_pills",
            on_change=_on_news_pills_change,
            label_visibility="collapsed",
        )
    with reset_col:
        st.button(
            "Reset Filters",
            key="w_news_reset_filters",
            on_click=reset_news_filters,
            use_container_width=True,
            help="Restore default news category, recency, ticker, and keyword filters.",
        )
    category = selected_pill

    if category == "All Categories":
        desc = "Consolidated headlines across Indian indices, sectors, global macro benchmarks, commodities, and FX."
    else:
        desc = str(NEWS_CATEGORIES.get(category, {}).get("description", ""))

    st.markdown(
        f'<div class="explain-box"><strong>{category}:</strong> {desc}</div>',
        unsafe_allow_html=True,
    )

    custom_tickers: Optional[List[str]] = None
    if custom_tickers_raw.strip():
        parsed: List[str] = []
        for sym in custom_tickers_raw.split(","):
            s = sym.strip().upper()
            if not s:
                continue
            if s.startswith("^") or "=" in s or "." in s:
                parsed.append(s)
            else:
                norm = normalize_nse_ticker(s)
                if norm:
                    parsed.append(norm)
        if parsed:
            custom_tickers = list(dict.fromkeys(parsed))

    if custom_tickers:
        st.info(
            f"Custom ticker filter active ({', '.join(custom_tickers)}) — "
            "category pills are bypassed until you clear the tickers filter."
        )

    with st.spinner("Fetching market headlines..."):
        if custom_tickers:
            articles: List[dict] = []
            seen = set()
            for t in custom_tickers:
                for item in fetch_ticker_news(t, category="Custom Ticker Feed", max_items=10):
                    dedup_key = item["link"] or item["title"].lower()
                    if dedup_key not in seen:
                        seen.add(dedup_key)
                        articles.append(item)
            articles.sort(key=lambda x: x["published_ts"], reverse=True)
            articles = articles[:max_articles]
        else:
            articles = fetch_category_news(category, limit=max_articles)

    if recency in ("Last 24h", "Last 7d"):
        window_secs = 86400.0 if recency == "Last 24h" else 7 * 86400.0
        cutoff_ts = datetime.now(timezone.utc).timestamp() - window_secs
        articles = [
            a for a in articles
            if a.get("published_ts", 0.0) <= 0.0 or a.get("published_ts", 0.0) >= cutoff_ts
        ]

    kw = keyword_query.strip().lower()
    if kw:
        articles = [
            a for a in articles
            if kw in a.get("title", "").lower()
            or kw in a.get("summary", "").lower()
            or kw in a.get("publisher", "").lower()
            or kw in a.get("category", "").lower()
        ]

    for a in articles:
        a["tone"] = classify_headline_tone(a.get("title", ""), a.get("summary", ""))

    source_options = get_news_sources(articles)
    if st.session_state.get("w_news_source") not in source_options:
        st.session_state["w_news_source"] = ALL_SOURCES_OPTION
    selected_source = st.selectbox(
        "Filter by Source",
        options=source_options,
        key="w_news_source",
    )
    articles = filter_news_by_source(articles, selected_source)

    publishers = len({a.get("publisher", "") for a in articles if a.get("publisher")})
    categories_hit = len({a.get("category", "") for a in articles if a.get("category")})
    latest_ts = articles[0]["published_at"] if articles else "N/A"

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(render_metric_card("Articles", f"{len(articles)}", "metric-neutral"), unsafe_allow_html=True)
    with m2:
        st.markdown(render_metric_card("Publishers / Categories", f"{publishers} / {categories_hit}", "metric-neutral"), unsafe_allow_html=True)
    with m3:
        st.markdown(render_metric_card("Latest Headline", latest_ts, "metric-neutral"), unsafe_allow_html=True)

    st.markdown("###")
    render_news_cards(articles, csv_filename="quantengine_market_news.csv")
# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Stock market and category news views for QuantEngine v2."""

import re
from datetime import datetime, timezone
from html import escape
from typing import List, Optional

import pandas as pd
import streamlit as st

from quantv2.core.quant_engine import STOCK_UNIVERSE, normalize_nse_ticker
from quantv2.data.data_layer import (
    NEWS_CATEGORIES,
    fetch_category_news,
    fetch_ticker_news,
)
from quantv2.ui.views.helpers import (
    dataframe_to_safe_csv_bytes,
    empty_filter_guidance,
    escape_markdown,
    render_metric_card,
    safe_external_url,
    safe_filename,
)

_POSITIVE_TERMS = {
    "rally", "rallies", "surge", "surges", "gain", "gains", "beat", "beats",
    "upgrade", "upgrades", "record", "growth", "profit", "profits", "bullish",
    "strong", "outperform", "boom", "rebound", "inflows", "jump", "jumps",
    "dividend", "buyback", "expansion", "approval",
}
_NEGATIVE_TERMS = {
    "fall", "falls", "drop", "drops", "slump", "slumps", "loss", "losses",
    "cut", "cuts", "downgrade", "downgrades", "crisis", "warn", "warns",
    "decline", "declines", "bearish", "weak", "crash", "outflows", "risk",
    "penalty", "default", "probe", "layoff", "slowdown",
}


# Ambiguous terms require directional market-related phrasing rather than a
# bare word match (e.g. court order, page margin, or Miss India).
_POSITIVE_CONTEXT_TERMS = {
    "order": re.compile(
        r"\b(?:(?:wins?|won|secures?|secured|bags?|bagged|lands?|landed)\s+"
        r"(?:(?:a|an|the|new|major|large|export|contract|firm)\s+){0,4}orders?"
        r"|order\s+book\s+(?:grows?|expands?|improves?))\b"
    ),
    "margin": re.compile(
        r"\b(?:margins?\s+(?:improves?|improved|expands?|expanded|widens?|widened)"
        r"|(?:improving|expanding|widening)\s+(?:(?:operating|profit|gross|net)\s+)?margins?)\b"
    ),
}
_NEGATIVE_CONTEXT_TERMS = {
    "miss": re.compile(
        r"\b(?:earnings|revenue|sales|profit|profits|eps|results)\s+"
        r"(?:(?:estimates?|targets?|expectations?)\s+)?(?:miss|misses|missed)\b"
    ),
}


def classify_headline_tone(title: str, summary: str = "") -> str:
    """Classify headline tone as Positive, Negative, or Neutral using financial keywords."""
    text = f"{title} {summary}".lower()
    tokens = set(re.findall(r"[a-z]+", text))
    pos_matches = tokens & _POSITIVE_TERMS
    neg_matches = tokens & _NEGATIVE_TERMS
    # Match title and summary separately so phrases cannot span fields.
    fields = (title.lower(), summary.lower())
    pos_matches.update(term for term, pattern in _POSITIVE_CONTEXT_TERMS.items() if any(
        pattern.search(field) for field in fields
    ))
    neg_matches.update(term for term, pattern in _NEGATIVE_CONTEXT_TERMS.items() if any(
        pattern.search(field) for field in fields
    ))
    pos_hits = len(pos_matches)
    neg_hits = len(neg_matches)
    if pos_hits > neg_hits:
        return "Positive"
    if neg_hits > pos_hits:
        return "Negative"
    return "Neutral"


def _format_source_label(source_ticker: str) -> str:
    clean = source_ticker.replace(".NS", "")
    return STOCK_UNIVERSE.get(source_ticker, clean)


def render_news_cards(
    articles: List[dict],
    empty_message: str = empty_filter_guidance(item_label="articles"),
    csv_filename: str = "market_news.csv",
) -> None:
    """Render normalized market news items with safe external links and CSV export."""
    if not articles:
        st.info(empty_message)
        return

    for item in articles:
        tone = item.get("tone") or classify_headline_tone(item.get("title", ""), item.get("summary", ""))
        with st.container(border=True):
            header_col, link_col = st.columns([5, 1])
            with header_col:
                safe_title = escape_markdown(item.get("title", ""))
                if safe_title:
                    st.markdown(f"**{safe_title}**")
                source_name = _format_source_label(item.get("source_ticker", ""))
                safe_tone = escape_markdown(tone)
                meta_parts = [
                    escape_markdown(item.get("publisher", "Yahoo Finance")),
                    escape_markdown(item.get("published_at", "Recent")),
                    escape_markdown(item.get("category", "Market News")),
                    escape_markdown(source_name),
                    f"Tone: {safe_tone}" if safe_tone else "",
                ]
                st.caption(" | ".join(p for p in meta_parts if p))
                summary = escape_markdown(item.get("summary", ""))
                if summary:
                    st.write(summary)
            with link_col:
                raw_link = item.get("link", "")
                safe_url = safe_external_url(raw_link)
                if safe_url:
                    safe_href = escape(safe_url, quote=True)
                    st.markdown(
                        f'<a href="{safe_href}" target="_blank" rel="noopener noreferrer" '
                        'style="display:block; text-align:center; padding:0.45rem 0.75rem; '
                        'border:1px solid #5b7fff; border-radius:0.5rem; color:#e8e8ef; '
                        'background:rgba(91,127,255,0.12); text-decoration:none; '
                        'font-size:0.9rem; font-weight:500;">Read</a>',
                        unsafe_allow_html=True,
                    )
                elif raw_link:
                    st.caption("Link unavailable")

    export_rows = [
        {
            "title": a.get("title", ""),
            "tone": a.get("tone") or classify_headline_tone(a.get("title", ""), a.get("summary", "")),
            "category": a.get("category", ""),
            "publisher": a.get("publisher", ""),
            "published_at": a.get("published_at", ""),
            "source_ticker": a.get("source_ticker", ""),
            "link": safe_external_url(a.get("link", "")),
            "summary": a.get("summary", ""),
        }
        for a in articles
    ]
    export_df = pd.DataFrame(export_rows)
    st.download_button(
        "Download News Feed CSV",
        data=dataframe_to_safe_csv_bytes(export_df, index=False),
        file_name=safe_filename(csv_filename, default="quantengine_market_news.csv"),
        mime="text/csv",
    )


ALL_SOURCES_OPTION = "All Sources"

DEFAULT_NEWS_FILTERS = {
    "w_news_category": "India Equities & Indices",
    "w_news_category_pills": "India Equities & Indices",
    "w_news_recency": "All",
    "w_news_tickers": "",
    "w_news_keyword": "",
    "w_news_source": ALL_SOURCES_OPTION,
    "w_news_limit": 20,
}


def get_news_sources(articles: List[dict]) -> List[str]:
    """Build sorted publisher source choices from loaded articles, prefixed by All Sources."""
    publishers = sorted(
        {str(a.get("publisher") or "").strip() for a in articles if str(a.get("publisher") or "").strip()}
    )
    return [ALL_SOURCES_OPTION] + publishers


def filter_news_by_source(articles: List[dict], selected_source: str) -> List[dict]:
    """Filter news articles to a specific publisher source while preserving order."""
    if not selected_source or selected_source == ALL_SOURCES_OPTION:
        return list(articles)
    return [a for a in articles if str(a.get("publisher") or "").strip() == selected_source]


def reset_news_filters() -> None:
    """Restore Market News search text and filter selections to defaults."""
    for key, default_val in DEFAULT_NEWS_FILTERS.items():
        st.session_state[key] = default_val


def _on_news_pills_change() -> None:
    chosen = st.session_state.get("w_news_category_pills")
    if chosen:
        st.session_state["w_news_category"] = chosen


def handle_market_news_mode(
    category: str = "India Equities & Indices",
    custom_tickers_raw: str = "",
    keyword_query: str = "",
    max_articles: int = 20,
    recency: str = "All",
) -> None:
    """Render the dedicated Stock Market & Category News section."""
    st.markdown('<div class="section-title">Stock Market & Category News</div>', unsafe_allow_html=True)

    cat_options = ["India Equities & Indices", "All Categories"] + [
        k for k in NEWS_CATEGORIES.keys() if k != "India Equities & Indices"
    ]
    if "w_news_category_pills" not in st.session_state or st.session_state["w_news_category_pills"] != category:
        st.session_state["w_news_category_pills"] = category if category in cat_options else cat_options[0]

    pill_col, reset_col = st.columns([5, 1])
    with pill_col:
        selected_pill = st.radio(
            "Category Quick Switch",
            options=cat_options,
            horizontal=True,
            key="w_news_category_pills",
            on_change=_on_news_pills_change,
            label_visibility="collapsed",
        )
    with reset_col:
        st.button(
            "Reset Filters",
            key="w_news_reset_filters",
            on_click=reset_news_filters,
            use_container_width=True,
            help="Restore default news category, recency, ticker, and keyword filters.",
        )
    category = selected_pill

    if category == "All Categories":
        desc = "Consolidated headlines across Indian indices, sectors, global macro benchmarks, commodities, and FX."
    else:
        desc = str(NEWS_CATEGORIES.get(category, {}).get("description", ""))

    st.markdown(
        f'<div class="explain-box"><strong>{category}:</strong> {desc}</div>',
        unsafe_allow_html=True,
    )

    custom_tickers: Optional[List[str]] = None
    if custom_tickers_raw.strip():
        parsed: List[str] = []
        for sym in custom_tickers_raw.split(","):
            s = sym.strip().upper()
            if not s:
                continue
            if s.startswith("^") or "=" in s or "." in s:
                parsed.append(s)
            else:
                norm = normalize_nse_ticker(s)
                if norm:
                    parsed.append(norm)
        if parsed:
            custom_tickers = list(dict.fromkeys(parsed))

    if custom_tickers:
        st.info(
            f"Custom ticker filter active ({', '.join(custom_tickers)}) — "
            "category pills are bypassed until you clear the tickers filter."
        )

    with st.spinner("Fetching market headlines..."):
        if custom_tickers:
            articles: List[dict] = []
            seen = set()
            for t in custom_tickers:
                for item in fetch_ticker_news(t, category="Custom Ticker Feed", max_items=10):
                    dedup_key = item["link"] or item["title"].lower()
                    if dedup_key not in seen:
                        seen.add(dedup_key)
                        articles.append(item)
            articles.sort(key=lambda x: x["published_ts"], reverse=True)
            articles = articles[:max_articles]
        else:
            articles = fetch_category_news(category, limit=max_articles)

    if recency in ("Last 24h", "Last 7d"):
        window_secs = 86400.0 if recency == "Last 24h" else 7 * 86400.0
        cutoff_ts = datetime.now(timezone.utc).timestamp() - window_secs
        articles = [
            a for a in articles
            if a.get("published_ts", 0.0) <= 0.0 or a.get("published_ts", 0.0) >= cutoff_ts
        ]

    kw = keyword_query.strip().lower()
    if kw:
        articles = [
            a for a in articles
            if kw in a.get("title", "").lower()
            or kw in a.get("summary", "").lower()
            or kw in a.get("publisher", "").lower()
            or kw in a.get("category", "").lower()
        ]

    for a in articles:
        a["tone"] = classify_headline_tone(a.get("title", ""), a.get("summary", ""))

    source_options = get_news_sources(articles)
    if st.session_state.get("w_news_source") not in source_options:
        st.session_state["w_news_source"] = ALL_SOURCES_OPTION
    selected_source = st.selectbox(
        "Filter by Source",
        options=source_options,
        key="w_news_source",
    )
    articles = filter_news_by_source(articles, selected_source)

    publishers = len({a.get("publisher", "") for a in articles if a.get("publisher")})
    categories_hit = len({a.get("category", "") for a in articles if a.get("category")})
    latest_ts = articles[0]["published_at"] if articles else "N/A"

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(render_metric_card("Articles", f"{len(articles)}", "metric-neutral"), unsafe_allow_html=True)
    with m2:
        st.markdown(render_metric_card("Publishers / Categories", f"{publishers} / {categories_hit}", "metric-neutral"), unsafe_allow_html=True)
    with m3:
        st.markdown(render_metric_card("Latest Headline", latest_ts, "metric-neutral"), unsafe_allow_html=True)

    st.markdown("###")
    render_news_cards(articles, csv_filename="quantengine_market_news.csv")
