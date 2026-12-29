# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Stock market and category news views for QuantEngine v2."""

import re
from datetime import datetime, timezone
from typing import List, Optional

import pandas as pd
import streamlit as st

from data_layer import (
    NEWS_CATEGORIES,
    fetch_category_news,
    fetch_ticker_news,
)
from quant_engine import STOCK_UNIVERSE, normalize_nse_ticker
from views.helpers import render_metric_card, safe_filename, safe_external_url

_POSITIVE_TERMS = {
    "rally", "rallies", "surge", "surges", "gain", "gains", "beat", "beats",
    "upgrade", "upgrades", "record", "growth", "profit", "profits", "bullish",
    "strong", "outperform", "boom", "rebound", "inflows", "jump", "jumps",
}
_NEGATIVE_TERMS = {
    "fall", "falls", "drop", "drops", "slump", "slumps", "loss", "losses",
    "cut", "cuts", "downgrade", "downgrades", "crisis", "warn", "warns",
    "decline", "declines", "bearish", "weak", "crash", "outflows", "risk",
}


def classify_headline_tone(title: str, summary: str = "") -> str:
    """Classify headline tone as Positive, Negative, or Neutral using financial keywords."""
    tokens = set(re.findall(r"[a-z]+", f"{title} {summary}".lower()))
    pos_hits = len(tokens & _POSITIVE_TERMS)
    neg_hits = len(tokens & _NEGATIVE_TERMS)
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
    empty_message: str = "No recent market news articles matched your filters.",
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
                st.markdown(f"**{item['title']}**")
                source_name = _format_source_label(item.get("source_ticker", ""))
                meta_parts = [
                    item.get("publisher", "Yahoo Finance"),
                    item.get("published_at", "Recent"),
                    item.get("category", "Market News"),
                    source_name,
                    f"Tone: {tone}",
                ]
                st.caption(" | ".join(p for p in meta_parts if p))
                summary = item.get("summary", "").strip()
                if summary:
                    st.write(summary)
            with link_col:
                # Provider-supplied links are only rendered when they pass
                # validation; anything else falls back to plain text so an
                # unsafe scheme can never become a clickable anchor.
                url = safe_external_url(item.get("link", ""))
                if url:
                    st.link_button("Read", url, use_container_width=True)
                elif item.get("link"):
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
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name=safe_filename(csv_filename, default="quantengine_market_news.csv"),
        mime="text/csv",
    )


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

    selected_pill = st.radio(
        "Category Quick Switch",
        options=cat_options,
        horizontal=True,
        key="w_news_category_pills",
        on_change=_on_news_pills_change,
        label_visibility="collapsed",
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
