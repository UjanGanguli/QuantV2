# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""
╔══════════════════════════════════════════════════════════════════╗
║   QUANTITATIVE TRADING STRATEGY ENGINE  v2.0                     ║
║   Production-Grade Multi-Factor Signal + Portfolio Construction  ║
║   Walk-Forward Validation · Vol-Targeting · Regime Detection     ║
║   Cross-Sectional Ranking · Monte Carlo · Significance Testing   ║
║   Author: Ujan | Built for NSE Equities                          ║
╚══════════════════════════════════════════════════════════════════╝
"""

import hashlib
import json
import math
import re
from datetime import date, timedelta
from typing import Optional

import pandas as pd
import streamlit as st

from quantv2.core.log_safety import get_safe_logger, safe_log_value
from quantv2.core.quant_engine import (
    STOCK_SECTORS,
    STOCK_UNIVERSE,
    UNIVERSE_PRESETS,
    normalize_nse_ticker,
)
from quantv2.core.workload_limits import WorkloadLimitError, validate_preset_workload
from quantv2.data.data_layer import (
    NEWS_CATEGORIES,
    fetch_category_news,
    fetch_data,
    fetch_multi,
    fetch_ticker_news,
)
from quantv2.ui.views import (
    FACTOR_TOOLTIPS,
    get_print_friendly_css,
    handle_cross_sectional_mode,
    handle_finance_glossary_mode,
    handle_market_news_mode,
    handle_single_stock_mode,
    safe_filename,
)
from quantv2.ui.views.glossary import GLOSSARY_CATEGORIES

logger = get_safe_logger(__name__)

# ══════════════════════════════════════════════════════════════════
# PAGE CONFIG & THEME
# ══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="QuantEngine v2",
    page_icon="Q",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown("""
<style> /* Audit fix: keep 2-3 digit MA values fully visible in narrow sidebar columns */ [data-testid="stNumberInput"] input { min-width: 3.5rem !important; padding-right: 0.25rem !important; } [data-testid="stNumberInput"] button { min-width: 1.25rem !important; padding: 0 !important; } [data-testid="stMetricLabel"] { opacity: 0.92 !important; }
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;700&family=Outfit:wght@300;400;500;600;700&display=swap');

    :root {
        --bg-primary: #0a0a0f;
        --bg-card: #12121a;
        --bg-card-hover: #1a1a28;
        --accent-green: #00e88f;
        --accent-red: #ff4757;
        --accent-blue: #5b7fff;
        --accent-amber: #ffb347;
        --accent-purple: #a855f7;
        --text-primary: #e8e8ef;
        --text-muted: #6b6b80;
        --border: #1e1e30;
    }

        .stApp { font-family: 'Outfit', sans-serif; } .main-header{line-height:1.15!important;padding-top:.25rem!important;overflow-wrap:break-word} .sub-header{margin-top:4px!important;line-height:1.5!important} .metric-card{overflow:visible!important;white-space:normal!important;word-break:break-word!important} .metric-value,[data-testid="stMetricValue"]{white-space:normal!important;overflow-wrap:anywhere!important} .stButton>button{white-space:normal!important;height:auto!important;min-height:2.5rem!important} [data-testid="stToggle"]{margin-top:.5rem!important} [data-testid="stNumberInput"]{min-width:0!important} [data-testid="stNumberInput"] input{padding-right:0.5rem!important} [data-testid="stSliderTickBarMin"],[data-testid="stSliderTickBarMax"]{opacity:1!important} @media (prefers-color-scheme: light){.metric-card{background:#111827!important;color:#e5e7eb!important;border-color:#1f2937!important}} @media (max-width:900px){.main-header{font-size:1.55rem!important}.sub-header{font-size:.72rem!important}[data-testid="stHorizontalBlock"]{flex-wrap:wrap!important}[data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:1 1 45%!important;min-width:45%!important}[data-testid="stSidebar"]{min-width:260px!important;max-width:85vw!important}.block-container{padding-left:1rem!important;padding-right:1rem!important}}
        /* Decluttered layout: tighter rhythm, sticky primary action, calmer chrome */
        .block-container { padding-top: 4.5rem; padding-bottom: 2rem; max-width: 1560px; }
        [data-testid="stVerticalBlock"] { gap: 0.75rem; }
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.6rem; }
        [data-testid="stSidebar"] .main-header { font-size: 1.45rem; white-space: nowrap; }
        [data-testid="stSidebar"] .sub-header { font-size: 0.62rem; letter-spacing: 1.1px; margin-top: 2px; }
        hr { margin: 0.75rem 0; }
        [data-testid="stSidebar"] hr { margin: 0.5rem 0; }
        .stButton > button, .stDownloadButton > button { border-radius: 8px; }
        [data-testid="stExpander"] details { border-radius: 10px; }
        [data-testid="stSidebar"] .stButton:has(button[kind="primary"]) { position: sticky; bottom: 0.75rem; z-index: 5; }
        [data-testid="stSidebar"] button[kind="primary"] { box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45); }
        button:focus-visible, input:focus-visible { outline: 2px solid var(--accent-blue); outline-offset: 2px; }
        @media (max-width: 768px) {
            .block-container { padding: 4rem 1rem 1.5rem; }
            .main-header { font-size: 1.35rem; }
            .metric-card { padding: 12px; }
        }
        @media (prefers-reduced-motion: reduce) {
        * { transition: none !important; animation: none !important; }
    }

    .main-header {
        font-family: 'Outfit', sans-serif;
        font-size: 1.65rem; line-height: 1.15;
        font-weight: 700;
        letter-spacing: -0.5px;
        margin-bottom: 0;
        background: linear-gradient(135deg, #fff 0%, #5b7fff 50%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .sub-header {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        color: #6b6b80;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        margin-top: 4px;
    }

    .metric-card {
        background: linear-gradient(145deg, #12121a, #1a1a28);
        border: 1px solid #1e1e30;
        border-radius: 12px;
        padding: 14px 16px;
        margin: 6px 0;
    }

    .metric-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        color: #a8a8c0;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 4px;
    }

    .metric-value {
        font-family: 'Outfit', sans-serif;
        font-size: 1.45rem;
        font-weight: 700;
        color: #e8e8ef;
    }

    .metric-positive { color: #00e88f; }
    .metric-negative { color: #ff6b78; }
    .metric-neutral { color: #7c98ff; }
    .metric-highlight { color: #c084fc; }

    .metric-positive::before { content: "▲ "; font-size: 0.65em; vertical-align: middle; }
    .metric-negative::before { content: "▼ "; font-size: 0.65em; vertical-align: middle; }

    @media (prefers-color-scheme: light) {
        .metric-card {
            background: linear-gradient(145deg, #ffffff, #f3f4f6);
            border: 1px solid #d1d5db;
        }
        .metric-label { color: #374151; }
        .metric-value { color: #111827; }
        .metric-positive { color: #047857; }
        .metric-negative { color: #b91c1c; }
        .metric-neutral { color: #1d4ed8; }
        .metric-highlight { color: #6d28d9; }
    }

    .signal-buy {
        background: rgba(0, 232, 143, 0.12);
        color: #00e88f;
        padding: 4px 14px;
        border-radius: 20px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid rgba(0, 232, 143, 0.25);
        display: inline-block;
    }

    .signal-hold {
        background: rgba(107, 107, 128, 0.12);
        color: #6b6b80;
        padding: 4px 14px;
        border-radius: 20px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid rgba(107, 107, 128, 0.25);
        display: inline-block;
    }

    .section-title {
        font-family: 'Outfit', sans-serif;
        font-size: 1.1rem;
        font-weight: 600;
        color: #e8e8ef;
        padding-bottom: 8px;
        border-bottom: 1px solid #1e1e30;
        margin: 18px 0 10px 0;
    }

    .explain-box {
        background: rgba(91, 127, 255, 0.06);
        border-left: 3px solid #5b7fff;
        padding: 10px 14px;
        border-radius: 0 8px 8px 0;
        margin: 10px 0;
        font-size: 0.88rem;
        color: #a0a0b8;
        line-height: 1.6;
    }

    .explain-box-warn {
        background: rgba(255, 179, 71, 0.06);
        border-left: 3px solid #ffb347;
        padding: 10px 14px;
        border-radius: 0 8px 8px 0;
        margin: 10px 0;
        font-size: 0.88rem;
        color: #a0a0b8;
        line-height: 1.6;
    }

    .explain-box-purple {
        background: rgba(168, 85, 247, 0.06);
        border-left: 3px solid #a855f7;
        padding: 10px 14px;
        border-radius: 0 8px 8px 0;
        margin: 10px 0;
        font-size: 0.88rem;
        color: #a0a0b8;
        line-height: 1.6;
    }

    .regime-bull {
        background: rgba(0, 232, 143, 0.15);
        color: #00e88f;
        padding: 3px 12px;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
    }

    .regime-bear {
        background: rgba(255, 71, 87, 0.15);
        color: #ff4757;
        padding: 3px 12px;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
    }

    .regime-neutral {
        background: rgba(91, 127, 255, 0.15);
        color: #5b7fff;
        padding: 3px 12px;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
    }

    .stat-sig {
        background: rgba(0, 232, 143, 0.1);
        border: 1px solid rgba(0, 232, 143, 0.3);
        padding: 8px 16px;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
    }

    .stat-insig {
        background: rgba(255, 71, 87, 0.1);
        border: 1px solid rgba(255, 71, 87, 0.3);
        padding: 8px 16px;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display:none;}

    div[data-testid="stSidebar"] {
        background: #0d0d14;
        border-right: 1px solid #1e1e30;
    }

    div[data-testid="stSidebar"] .stMarkdown p {
        font-family: 'Outfit', sans-serif;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# PRESET SYNC & VALIDATION HELPERS


def _clamp_int(val: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(float(val)))))


def _clamp_float(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


DATE_RANGE_PRESET_DAYS = {
    "1Y": 365,
    "3Y": 365 * 3,
    "5Y": 365 * 5,
}
DEFAULT_HISTORY_FLOOR = date(2000, 1, 1)


def compute_date_preset_range(
    preset_label: str,
    end_date: Optional[date] = None,
    min_available_date: Optional[date] = None,
) -> tuple[date, date]:
    """Compute a valid (start_date, end_date) pair for a named date range preset."""
    end_dt = end_date or date.today()
    if preset_label in DATE_RANGE_PRESET_DAYS:
        start_dt = end_dt - timedelta(days=DATE_RANGE_PRESET_DAYS[preset_label])
    elif preset_label == "Max":
        start_dt = min_available_date if min_available_date is not None else DEFAULT_HISTORY_FLOOR
    else:
        raise ValueError(f"Unknown date range preset: {preset_label}")

    if min_available_date is not None and start_dt < min_available_date:
        start_dt = min_available_date
    if start_dt >= end_dt:
        start_dt = end_dt - timedelta(days=1)
    return start_dt, end_dt


def _get_loaded_min_date(mode: str, selected_ticker: str) -> Optional[date]:
    """Return the earliest available date from active session results if applicable."""
    if mode == "Single Stock":
        res = st.session_state.get("results_single_v2")
        if res and res.get("ticker") == selected_ticker:
            raw_df = res.get("raw_df")
            if isinstance(raw_df, pd.DataFrame) and not raw_df.empty:
                min_ts = pd.Timestamp(raw_df.index.min())
                if pd.notna(min_ts):
                    return min_ts.date()
    return None


def _apply_date_preset(preset_label: str, min_available_date: Optional[date] = None) -> None:
    """Apply a date range preset to the custom Start/End Date session state."""
    start_dt, end_dt = compute_date_preset_range(
        preset_label,
        end_date=date.today(),
        min_available_date=min_available_date,
    )
    st.session_state["w_start_date"] = start_dt
    st.session_state["w_end_date"] = end_dt


def _on_universe_preset_change():
    preset_name = st.session_state.get("w_universe_preset")
    if preset_name in UNIVERSE_PRESETS:
        st.session_state["w_selected_universe"] = list(UNIVERSE_PRESETS[preset_name])


_VALID_QUERY_TICKER_RE = re.compile(r"^[A-Z0-9&._^-]{1,24}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

MODE_OPTIONS = ("Single Stock", "Cross-Sectional", "Market News", "Finance Glossary")
BENCHMARK_OPTIONS = ("Buy & Hold (Stock)", "Nifty 50 (^NSEI)")
PORT_METHOD_OPTIONS = ("inverse_vol", "equal_weight", "signal_weighted", "min_variance", "risk_parity")
PERIOD_OPTIONS = ("1y", "2y", "5y")
EXECUTION_TIMING_OPTIONS = ("next_open", "next_close", "same_close")
WF_OBJECTIVE_OPTIONS = ("sharpe", "calmar", "total_return")
WF_WINDOW_MODE_OPTIONS = ("rolling", "expanding")

PRESET_SCHEMA: dict[str, tuple] = {
    "mode": ("enum", MODE_OPTIONS),
    "selected_ticker": ("ticker",),
    "benchmark_choice": ("enum", BENCHMARK_OPTIONS),
    "universe_preset": ("universe_preset",),
    "cs_universe_tickers": ("ticker_list",),
    "top_n": ("int", 3, 10),
    "port_method": ("enum", PORT_METHOD_OPTIONS),
    "max_sector_pct": ("pct", 25.0, 100.0),
    "rank_buffer": ("int", 0, 5),
    "run_long_short": ("bool",),
    "bottom_n": ("int", 3, 10),
    "rebal_freq": ("int", 5, 60),
    "run_ic": ("bool",),
    "cs_regime_scale": ("bool",),
    "period": ("enum", PERIOD_OPTIONS),
    "use_custom_dates": ("bool",),
    "start_date": ("date",),
    "end_date": ("date",),
    "ma_fast": ("int", 5, 50),
    "ma_slow": ("int", 20, 200),
    "wt_mom": ("float", 0.0, 2.0),
    "wt_mr": ("float", 0.0, 2.0),
    "wt_vol": ("float", 0.0, 2.0),
    "use_vol_sizing": ("bool",),
    "target_vol": ("pct", 5.0, 30.0),
    "max_position": ("pct", 20.0, 100.0),
    "regime_aware": ("bool",),
    "quality_filter": ("bool",),
    "initial_capital": ("float", 1000.0, None),
    "slippage": ("int", 0, None),
    "commission": ("int", 0, None),
    "execution_timing": ("enum", EXECUTION_TIMING_OPTIONS),
    "include_nse_charges": ("bool",),
    "integer_shares": ("bool",),
    "risk_free_rate": ("pct", 0.0, 10.0),
    "use_wilder_rsi": ("bool",),
    "check_intraday_stops": ("bool",),
    "atr_stop_mult": ("float", 0.0, 6.0),
    "trailing_stop_pct": ("pct", 0.0, 25.0),
    "min_hold_days": ("int", 0, 60),
    "max_hold_days": ("int", 0, 252),
    "exit_mc_threshold": ("float", 0.90, 1.10),
    "rsi_exit": ("int", 50, 95),
    "mc_exit_horizon": ("int", 1, 30),
    "mc_exit_sims": ("int", 100, 2000),
    "lookback": ("int", 20, 120),
    "random_seed": ("int", 0, 99999),
    "run_wf": ("bool",),
    "wf_folds": ("int", 3, 8),
    "wf_train_pct": ("pct", 50.0, 85.0),
    "wf_objective": ("enum", WF_OBJECTIVE_OPTIONS),
    "wf_window_mode": ("enum", WF_WINDOW_MODE_OPTIONS),
    "short_borrow_bps": ("float", 0.0, 500.0),
    "run_sig_test": ("bool",),
}


def _sanitize_preset_label(value: object, max_len: int = 40) -> str:
    """Return a single-line, Markdown-safe label truncated for preset error messages."""
    text = str(value).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned = "".join(ch for ch in text if ord(ch) >= 0x20 and ord(ch) != 0x7F)
    cleaned = cleaned.replace("`", "'")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len] + "..."
    return cleaned or "<empty>"


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError("Preset JSON must not contain NaN or Infinity values.")


def _parse_strict_preset_json(raw_bytes: bytes) -> dict:
    """Decode UTF-8 preset JSON while rejecting NaN, Infinity, and non-object roots."""
    loaded_cfg = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_nonfinite_json)
    if not isinstance(loaded_cfg, dict):
        raise ValueError("Preset JSON must be an object.")
    return loaded_cfg


def _is_valid_preset_ticker(value: object) -> bool:
    if not isinstance(value, str):
        return False
    cleaned = value.strip().upper()
    return bool(cleaned) and (value in STOCK_UNIVERSE or bool(_VALID_QUERY_TICKER_RE.match(cleaned)))


def _is_valid_iso_date(value: object) -> bool:
    if not isinstance(value, str) or not _ISO_DATE_RE.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def validate_preset(preset: object) -> Optional[str]:
    """Validate a preset dictionary against PRESET_SCHEMA without mutating state.

    Returns None when valid, or a short single-line error message naming the failing
    field and reason.
    """
    if not isinstance(preset, dict):
        return "Invalid preset: expected a JSON object."

    for key in preset.keys():
        if not isinstance(key, str):
            return f"Invalid preset: non-string key ({_sanitize_preset_label(key)})."
        if key not in PRESET_SCHEMA:
            return f"Invalid preset: unknown field '{_sanitize_preset_label(key)}'."

    for key, val in preset.items():
        spec = PRESET_SCHEMA[key]
        kind = spec[0]
        if kind == "bool":
            if not isinstance(val, bool):
                return f"Invalid preset field '{key}': expected a boolean."
        elif kind == "int":
            lo, hi = spec[1], spec[2]
            if not isinstance(val, int) or isinstance(val, bool):
                return f"Invalid preset field '{key}': expected an integer."
            if val < lo or (hi is not None and val > hi):
                bounds = f"{lo} to {hi}" if hi is not None else f">= {lo}"
                return f"Invalid preset field '{key}': value must be in range {bounds}."
        elif kind == "float":
            lo, hi = spec[1], spec[2]
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                return f"Invalid preset field '{key}': expected a finite number."
            fval = float(val)
            if fval < lo or (hi is not None and fval > hi):
                bounds = f"{lo} to {hi}" if hi is not None else f">= {lo}"
                return f"Invalid preset field '{key}': value must be in range {bounds}."
        elif kind == "pct":
            pct_lo, pct_hi = spec[1], spec[2]
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                return f"Invalid preset field '{key}': expected a finite number."
            fval = float(val)
            pct = fval if fval > 1.0 else fval * 100.0
            if pct < pct_lo or pct > pct_hi:
                return f"Invalid preset field '{key}': equivalent percentage must be between {pct_lo:g}% and {pct_hi:g}%."
        elif kind == "enum":
            allowed = spec[1]
            if not isinstance(val, str) or val not in allowed:
                return f"Invalid preset field '{key}': unsupported option '{_sanitize_preset_label(val)}'."
        elif kind == "universe_preset":
            if not isinstance(val, str) or val not in UNIVERSE_PRESETS:
                return f"Invalid preset field '{key}': unknown universe preset '{_sanitize_preset_label(val)}'."
        elif kind == "ticker":
            if not _is_valid_preset_ticker(val):
                return f"Invalid preset field '{key}': invalid ticker '{_sanitize_preset_label(val)}'."
        elif kind == "ticker_list":
            if not isinstance(val, list) or not val:
                return f"Invalid preset field '{key}': expected a non-empty list of tickers."
            for item in val:
                if not _is_valid_preset_ticker(item):
                    return f"Invalid preset field '{key}': invalid ticker '{_sanitize_preset_label(item)}'."
        elif kind == "date":
            if val is not None and not _is_valid_iso_date(val):
                return f"Invalid preset field '{key}': expected YYYY-MM-DD date or null."

    if "ma_fast" in preset and "ma_slow" in preset:
        if preset["ma_fast"] >= preset["ma_slow"]:
            return "Invalid preset: 'ma_fast' must be strictly smaller than 'ma_slow'."

    if preset.get("start_date") is not None and preset.get("end_date") is not None:
        if preset["start_date"] >= preset["end_date"]:
            return "Invalid preset: 'start_date' must be earlier than 'end_date'."

    if "min_hold_days" in preset and "max_hold_days" in preset:
        if preset["max_hold_days"] > 0 and preset["min_hold_days"] > preset["max_hold_days"]:
            return "Invalid preset: 'min_hold_days' must not exceed 'max_hold_days'."

    return None


def sync_preset_to_session_state(preset: dict) -> Optional[str]:
    """Validate and atomically sync preset fields into Streamlit sidebar widget state."""
    err = validate_preset(preset)
    if err is not None:
        return err
    try:
        validate_preset_workload(preset)
    except WorkloadLimitError as exc:
        return str(exc)

    if "mode" in preset:
        st.session_state["w_mode"] = preset["mode"]
    if "selected_ticker" in preset:
        t = str(preset["selected_ticker"])
        if t in STOCK_UNIVERSE:
            st.session_state["w_selected_ticker"] = t
            st.session_state["w_custom_ticker"] = ""
        elif t:
            st.session_state["w_custom_ticker"] = t
    if "benchmark_choice" in preset:
        st.session_state["w_benchmark_choice"] = preset["benchmark_choice"]
    if "universe_preset" in preset:
        st.session_state["w_universe_preset"] = preset["universe_preset"]
        if "cs_universe_tickers" not in preset:
            st.session_state["w_selected_universe"] = list(UNIVERSE_PRESETS[preset["universe_preset"]])
    if "cs_universe_tickers" in preset:
        raw_list = [normalize_nse_ticker(str(x)) for x in preset["cs_universe_tickers"]]
        raw_list = [x for x in raw_list if x]
        st.session_state["w_selected_universe"] = [x for x in raw_list if x in STOCK_UNIVERSE]
        st.session_state["w_extra_universe"] = ", ".join(x for x in raw_list if x not in STOCK_UNIVERSE)
    if "top_n" in preset:
        st.session_state["w_top_n"] = _clamp_int(preset["top_n"], 3, 10)
    if "port_method" in preset:
        st.session_state["w_port_method"] = preset["port_method"]
    if "max_sector_pct" in preset:
        val = float(preset["max_sector_pct"])
        pct = val if val > 1.0 else val * 100.0
        st.session_state["w_max_sector_pct_num"] = _clamp_int(round(pct / 5.0) * 5, 25, 100)
    if "rank_buffer" in preset:
        st.session_state["w_rank_buffer"] = _clamp_int(preset["rank_buffer"], 0, 5)
    if "run_long_short" in preset:
        st.session_state["w_run_long_short"] = bool(preset["run_long_short"])
    if "bottom_n" in preset:
        st.session_state["w_bottom_n"] = _clamp_int(preset["bottom_n"], 3, 10)
    if "rebal_freq" in preset:
        st.session_state["w_rebal_freq"] = _clamp_int(preset["rebal_freq"], 5, 60)
    if "run_ic" in preset:
        st.session_state["w_run_ic"] = bool(preset["run_ic"])
    if "cs_regime_scale" in preset:
        st.session_state["w_cs_regime_scale"] = bool(preset["cs_regime_scale"])
    if "period" in preset:
        st.session_state["w_period"] = preset["period"]
    if "use_custom_dates" in preset:
        st.session_state["w_use_custom_dates"] = bool(preset["use_custom_dates"])
    if preset.get("start_date") is not None:
        st.session_state["w_start_date"] = date.fromisoformat(preset["start_date"])
    if preset.get("end_date") is not None:
        st.session_state["w_end_date"] = date.fromisoformat(preset["end_date"])
    if "ma_fast" in preset:
        st.session_state["w_ma_fast"] = _clamp_int(preset["ma_fast"], 5, 50)
    if "ma_slow" in preset:
        st.session_state["w_ma_slow"] = _clamp_int(preset["ma_slow"], 20, 200)
    if "wt_mom" in preset:
        st.session_state["w_wt_mom"] = _clamp_float(preset["wt_mom"], 0.0, 2.0)
    if "wt_mr" in preset:
        st.session_state["w_wt_mr"] = _clamp_float(preset["wt_mr"], 0.0, 2.0)
    if "wt_vol" in preset:
        st.session_state["w_wt_vol"] = _clamp_float(preset["wt_vol"], 0.0, 2.0)
    if "use_vol_sizing" in preset:
        st.session_state["w_use_vol_sizing"] = bool(preset["use_vol_sizing"])
    if "target_vol" in preset:
        val = float(preset["target_vol"])
        pct = val if val > 1.0 else val * 100.0
        st.session_state["w_target_vol_pct"] = _clamp_int(pct, 5, 30)
    if "max_position" in preset:
        val = float(preset["max_position"])
        pct = val if val > 1.0 else val * 100.0
        st.session_state["w_max_position_pct"] = _clamp_int(round(pct / 5.0) * 5, 20, 100)
    if "regime_aware" in preset:
        st.session_state["w_regime_aware"] = bool(preset["regime_aware"])
    if "quality_filter" in preset:
        st.session_state["w_quality_filter"] = bool(preset["quality_filter"])
    if "initial_capital" in preset:
        st.session_state["w_initial_capital"] = max(1000, int(round(float(preset["initial_capital"]))))
    if "slippage" in preset:
        st.session_state["w_slippage"] = max(0, int(preset["slippage"]))
    if "commission" in preset:
        st.session_state["w_commission"] = max(0, int(preset["commission"]))
    if "execution_timing" in preset:
        st.session_state["w_execution_timing"] = preset["execution_timing"]
    if "include_nse_charges" in preset:
        st.session_state["w_include_nse_charges"] = bool(preset["include_nse_charges"])
    if "integer_shares" in preset:
        st.session_state["w_integer_shares"] = bool(preset["integer_shares"])
    if "risk_free_rate" in preset:
        val = float(preset["risk_free_rate"])
        pct = val if val > 1.0 else val * 100.0
        st.session_state["w_risk_free_rate_pct"] = _clamp_float(round(pct * 2.0) / 2.0, 0.0, 10.0)
    if "use_wilder_rsi" in preset:
        st.session_state["w_use_wilder_rsi"] = bool(preset["use_wilder_rsi"])
    if "check_intraday_stops" in preset:
        st.session_state["w_check_intraday_stops"] = bool(preset["check_intraday_stops"])
    if "atr_stop_mult" in preset:
        st.session_state["w_atr_stop_mult"] = _clamp_float(preset["atr_stop_mult"], 0.0, 6.0)
    if "trailing_stop_pct" in preset:
        val = float(preset["trailing_stop_pct"])
        pct = val if val > 1.0 else val * 100.0
        st.session_state["w_trailing_stop_pct"] = _clamp_int(pct, 0, 25)
    if "min_hold_days" in preset:
        st.session_state["w_min_hold_days"] = _clamp_int(preset["min_hold_days"], 0, 60)
    if "max_hold_days" in preset:
        st.session_state["w_max_hold_days"] = _clamp_int(preset["max_hold_days"], 0, 252)
    if "exit_mc_threshold" in preset:
        st.session_state["w_exit_mc_threshold"] = _clamp_float(preset["exit_mc_threshold"], 0.90, 1.10)
    if "rsi_exit" in preset:
        st.session_state["w_rsi_exit"] = _clamp_int(preset["rsi_exit"], 50, 95)
    if "mc_exit_horizon" in preset:
        st.session_state["w_mc_exit_horizon"] = _clamp_int(preset["mc_exit_horizon"], 1, 30)
    if "mc_exit_sims" in preset:
        st.session_state["w_mc_exit_sims"] = _clamp_int(preset["mc_exit_sims"], 100, 2000)
    if "lookback" in preset:
        st.session_state["w_lookback"] = _clamp_int(preset["lookback"], 20, 120)
    if "random_seed" in preset:
        st.session_state["w_random_seed"] = _clamp_int(preset["random_seed"], 0, 99999)
    if "run_wf" in preset:
        st.session_state["w_run_wf"] = bool(preset["run_wf"])
    if "wf_folds" in preset:
        st.session_state["w_wf_folds"] = _clamp_int(preset["wf_folds"], 3, 8)
    if "wf_train_pct" in preset:
        val = float(preset["wf_train_pct"])
        pct = val if val > 1.0 else val * 100.0
        st.session_state["w_wf_train_pct_num"] = _clamp_int(round(pct / 5.0) * 5, 50, 85)
    if "wf_objective" in preset:
        st.session_state["w_wf_objective"] = preset["wf_objective"]
    if "wf_window_mode" in preset:
        st.session_state["w_wf_window_mode"] = preset["wf_window_mode"]
    if "short_borrow_bps" in preset:
        st.session_state["w_short_borrow_bps"] = _clamp_int(round(float(preset["short_borrow_bps"]) / 25.0) * 25, 0, 500)
    if "run_sig_test" in preset:
        st.session_state["w_run_sig_test"] = bool(preset["run_sig_test"])
    return None


def _apply_preset_overrides(params: dict, preset: Optional[dict]) -> dict:
    """Apply validated preset overrides cleanly across both Single-Stock and Cross-Sectional modes."""
    if preset is None:
        return params
    err = validate_preset(preset)
    if err is not None:
        st.error(err)
        return dict(params)
    out = dict(params)
    for key, caster in (
        ("ma_fast", int),
        ("ma_slow", int),
        ("wt_mom", float),
        ("wt_mr", float),
        ("wt_vol", float),
        ("use_vol_sizing", bool),
        ("target_vol", float),
        ("max_position", float),
        ("regime_aware", bool),
        ("quality_filter", bool),
        ("initial_capital", float),
        ("slippage", int),
        ("commission", int),
        ("execution_timing", str),
        ("include_nse_charges", bool),
        ("integer_shares", bool),
        ("risk_free_rate", float),
        ("use_wilder_rsi", bool),
        ("check_intraday_stops", bool),
        ("atr_stop_mult", float),
        ("trailing_stop_pct", float),
        ("min_hold_days", int),
        ("max_hold_days", int),
        ("exit_mc_threshold", float),
        ("rsi_exit", float),
        ("mc_exit_horizon", int),
        ("mc_exit_sims", int),
        ("lookback", int),
        ("random_seed", int),
        ("top_n", int),
        ("port_method", str),
        ("max_sector_pct", float),
        ("rank_buffer", int),
        ("run_long_short", bool),
        ("bottom_n", int),
        ("rebal_freq", int),
        ("run_ic", bool),
        ("cs_regime_scale", bool),
        ("period", str),
        ("wf_folds", int),
        ("wf_train_pct", float),
        ("wf_objective", str),
        ("wf_window_mode", str),
        ("short_borrow_bps", float),
    ):
        if key in preset and preset[key] is not None:
            out[key] = caster(preset[key])
    if isinstance(preset.get("cs_universe_tickers"), list):
        cleaned = [normalize_nse_ticker(str(t)) for t in preset["cs_universe_tickers"]]
        cleaned = [t for t in cleaned if t]
        if cleaned:
            out["cs_universe_tickers"] = list(dict.fromkeys(cleaned))
    if preset.get("selected_ticker"):
        out["selected_ticker"] = normalize_nse_ticker(str(preset["selected_ticker"]))
    if preset.get("use_custom_dates") and preset.get("start_date") and preset.get("end_date"):
        out["start_date"] = str(preset["start_date"])
        out["end_date"] = str(preset["end_date"])
    return out


def _apply_starter_preset(name: str) -> None:
    preset = STARTER_PRESETS.get(name)
    if not preset:
        return
    cfg = dict(preset)
    err = validate_preset(cfg)
    if err is not None:
        st.session_state.pop("_preset_notice_v2", None)
        st.session_state["_preset_error_v2"] = f"Invalid starter preset: {err}"
        st.rerun()
    st.session_state.pop("_preset_error_v2", None)
    st.session_state["_pending_preset_v2"] = cfg
    st.session_state["_preset_notice_v2"] = f"Starter template '{name}' applied to sidebar controls."
    st.rerun()


STARTER_PRESETS = {
    "Balanced Swing": {
        "mode": "Single Stock",
        "selected_ticker": "RELIANCE.NS",
        "benchmark_choice": "Nifty 50 (^NSEI)",
        "period": "5y",
        "use_custom_dates": False,
        "ma_fast": 20,
        "ma_slow": 50,
        "wt_mom": 1.0,
        "wt_mr": 1.0,
        "wt_vol": 1.0,
        "use_vol_sizing": True,
        "target_vol": 0.15,
        "max_position": 1.0,
        "regime_aware": True,
        "quality_filter": True,
        "execution_timing": "next_open",
        "include_nse_charges": False,
        "integer_shares": False,
        "atr_stop_mult": 2.5,
        "use_wilder_rsi": True,
    },
    "Momentum Core": {
        "mode": "Cross-Sectional",
        "universe_preset": "All 20 NSE Large-Cap",
        "period": "5y",
        "use_custom_dates": False,
        "top_n": 5,
        "port_method": "risk_parity",
        "max_sector_pct": 0.40,
        "rank_buffer": 2,
        "run_long_short": True,
        "bottom_n": 5,
        "rebal_freq": 20,
        "run_ic": True,
        "cs_regime_scale": True,
        "ma_fast": 20,
        "ma_slow": 50,
        "wt_mom": 1.5,
        "wt_mr": 0.5,
        "wt_vol": 1.2,
        "use_vol_sizing": True,
        "target_vol": 0.15,
        "max_position": 1.0,
        "regime_aware": True,
        "quality_filter": True,
    },
    "NSE Cash Conservative": {
        "mode": "Single Stock",
        "selected_ticker": "TCS.NS",
        "benchmark_choice": "Buy & Hold (Stock)",
        "period": "5y",
        "use_custom_dates": False,
        "ma_fast": 25,
        "ma_slow": 100,
        "wt_mom": 1.0,
        "wt_mr": 0.8,
        "wt_vol": 1.0,
        "use_vol_sizing": True,
        "target_vol": 0.10,
        "max_position": 0.75,
        "regime_aware": True,
        "quality_filter": True,
        "execution_timing": "next_open",
        "include_nse_charges": True,
        "integer_shares": True,
        "atr_stop_mult": 2.0,
        "use_wilder_rsi": True,
    },
}


def _render_disclaimer() -> None:
    st.markdown("---")
    st.caption(
        "**Disclaimer:** This is a research & educational tool — not financial advice. "
        "Past backtest performance does not guarantee future results. Walk-forward validation "
        "and significance tests reduce but do not eliminate overfitting risk. Always do your own due diligence."
    )
    st.caption(
        "QuantEngine v2 | Created by Ujan Ganguli (@UjanGanguli) | "
        "Lead Developer: Shashank Singh (@ShashankS1011) | MIT License"
    )


# ══════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════


def resolve_query_ticker(raw_ticker: Optional[str]) -> Optional[str]:
    """Validate and normalize a ticker query parameter, returning None if invalid."""
    if raw_ticker is None:
        return None
    if isinstance(raw_ticker, (list, tuple)):
        raw_ticker = raw_ticker[0] if raw_ticker else ""
    cleaned = str(raw_ticker).strip().upper()
    if not cleaned or not _VALID_QUERY_TICKER_RE.match(cleaned):
        return None
    normalized = normalize_nse_ticker(cleaned)
    if not normalized or not _VALID_QUERY_TICKER_RE.match(normalized):
        return None
    return normalized


def _init_ticker_from_query_params() -> None:
    """Initialize ticker widget state from URL query params once on first load."""
    if st.session_state.get("_query_ticker_initialized"):
        return
    st.session_state["_query_ticker_initialized"] = True
    resolved = resolve_query_ticker(st.query_params.get("ticker"))
    if not resolved:
        return
    if resolved in STOCK_UNIVERSE:
        st.session_state["w_selected_ticker"] = resolved
        st.session_state["w_custom_ticker"] = ""
    else:
        st.session_state["w_custom_ticker"] = resolved


def _sync_ticker_to_query_params(ticker: str) -> None:
    """Persist the active ticker in URL query params for shareable links."""
    resolved = resolve_query_ticker(ticker)
    if not resolved:
        return
    if st.query_params.get("ticker") != resolved:
        st.query_params["ticker"] = resolved


def main():
    pending_preset = st.session_state.pop("_pending_preset_v2", None)
    if pending_preset is not None:
        preset_err = sync_preset_to_session_state(pending_preset)
        if preset_err is not None:
            st.session_state.pop("_preset_notice_v2", None)
            st.session_state["_preset_error_v2"] = preset_err
            st.error(preset_err)
    _init_ticker_from_query_params()

    # ── SIDEBAR ──
    with st.sidebar:
        st.markdown('<div class="main-header">QuantEngine v2</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub-header">production-grade strategy lab</div>', unsafe_allow_html=True)

        mode = st.radio(
            "Mode",
            list(MODE_OPTIONS),
            horizontal=True, key="w_mode", label_visibility="collapsed",
        )

        news_cat_options = ["India Equities & Indices", "All Categories"] + [
            k for k in NEWS_CATEGORIES.keys() if k != "India Equities & Indices"
        ]
        news_category = st.session_state.get("w_news_category", "India Equities & Indices")
        news_tickers_raw = ""
        news_keyword = ""
        news_limit = 20
        news_recency = "All"
        glossary_topic = "All Topics"
        run_btn = False

        if mode == "Finance Glossary":
            st.markdown("##### Glossary Settings")
            glossary_topic = st.selectbox(
                "Topic",
                options=GLOSSARY_CATEGORIES,
                key="w_glossary_topic",
                on_change=lambda: st.session_state.update(
                    {"w_glossary_topic_pills": st.session_state.get("w_glossary_topic")}
                ),
            )
            st.caption("Search any term or export the full glossary CSV from the main view.")
        elif mode == "Market News":
            st.markdown("##### News Feed Settings")
            news_category = st.selectbox(
                "Category",
                options=news_cat_options,
                key="w_news_category",
                on_change=lambda: st.session_state.update(
                    {"w_news_category_pills": st.session_state.get("w_news_category")}
                ),
            )
            news_recency = st.selectbox(
                "Recency",
                options=["All", "Last 24h", "Last 7d"],
                key="w_news_recency",
            )
            news_tickers_raw = st.text_input(
                "Filter by Tickers (optional)",
                placeholder="e.g. RELIANCE, TCS.NS, ^NSEI",
                key="w_news_tickers",
            )
            news_keyword = st.text_input(
                "Keyword Filter (optional)",
                placeholder="e.g. RBI, Nifty, earnings",
                key="w_news_keyword",
            )
            news_limit = st.slider("Max Headlines", 5, 40, 20, 5, key="w_news_limit")
            if st.button("Refresh News Feed", use_container_width=True):
                fetch_ticker_news.clear()
                fetch_category_news.clear()
                st.success("News cache cleared. Showing latest headlines.")
        elif mode == "Single Stock":
            st.markdown("##### Select Stock")
            selected_ticker = st.selectbox(
                "Ticker", options=list(STOCK_UNIVERSE.keys()),
                format_func=lambda x: f"{STOCK_UNIVERSE[x]}  ({x.replace('.NS','')})",
                label_visibility="collapsed",
                key="w_selected_ticker",
            )
            custom_ticker_raw = st.text_input(
                "Or enter custom NSE symbol",
                placeholder="e.g. HCLTECH or ZOMATO.NS",
                key="w_custom_ticker",
            )
            custom_ticker = normalize_nse_ticker(custom_ticker_raw)
            if custom_ticker:
                selected_ticker = custom_ticker
            _sync_ticker_to_query_params(selected_ticker)
            benchmark_choice = st.selectbox(
                "Benchmark",
                options=list(BENCHMARK_OPTIONS),
                key="w_benchmark_choice",
            )
            universe_preset = st.session_state.get("w_universe_preset", list(UNIVERSE_PRESETS.keys())[0])
            cs_universe_tickers = list(st.session_state.get("w_selected_universe", UNIVERSE_PRESETS[universe_preset]))
            top_n = int(st.session_state.get("w_top_n", 5))
            port_method = st.session_state.get("w_port_method", "inverse_vol")
            max_sector_pct = st.session_state.get("w_max_sector_pct_num", 50) / 100.0
            rank_buffer = int(st.session_state.get("w_rank_buffer", 2))
            run_long_short = bool(st.session_state.get("w_run_long_short", True))
            bottom_n = int(st.session_state.get("w_bottom_n", 5))
            rebal_freq = int(st.session_state.get("w_rebal_freq", 20))
            short_borrow_bps = float(st.session_state.get("w_short_borrow_bps", 100))
            run_ic = bool(st.session_state.get("w_run_ic", True))
            cs_regime_scale = bool(st.session_state.get("w_cs_regime_scale", False))
        else:
            st.markdown("##### Portfolio Settings")
            universe_preset = st.selectbox(
                "Universe Preset",
                options=list(UNIVERSE_PRESETS.keys()),
                key="w_universe_preset",
                on_change=_on_universe_preset_change,
            )
            selected_universe = st.multiselect(
                "Universe Tickers",
                options=list(STOCK_UNIVERSE.keys()),
                default=UNIVERSE_PRESETS[universe_preset],
                format_func=lambda x: x.replace(".NS", ""),
                key="w_selected_universe",
            )
            extra_universe_raw = st.text_input(
                "Extra NSE tickers (comma-separated)",
                placeholder="e.g. HCLTECH, TRENT.NS",
                key="w_extra_universe",
            )
            extra_universe = [
                normalize_nse_ticker(sym) for sym in extra_universe_raw.split(",") if normalize_nse_ticker(sym)
            ]
            cs_universe_tickers = list(dict.fromkeys(selected_universe + extra_universe))
            top_n = st.slider(
                "Top N Stocks", 3, 10, 5, key="w_top_n",
                help="Number of top-ranked stocks held in the long portfolio.",
            )
            port_method = st.selectbox(
                "Weighting Method",
                list(PORT_METHOD_OPTIONS),
                key="w_port_method",
                help="Allocation scheme used to size weights across selected top stocks.",
            )
            max_sector_pct = st.slider(
                "Max Sector Weight (%)", 25, 100, 50, 5, key="w_max_sector_pct_num",
                help="Caps total capital concentrated in any single NSE sector.",
            ) / 100.0
            rank_buffer = st.slider(
                "Rank Hysteresis Buffer", 0, 5, 2, key="w_rank_buffer",
                help="Keeps existing holdings unless their rank drops beyond Top N + Buffer.",
            )
            run_long_short = st.toggle("Long-Short Backtest", value=True, key="w_run_long_short")
            if run_long_short:
                bottom_n = st.slider("Short Bottom N", 3, 10, 5, key="w_bottom_n")
                rebal_freq = st.slider("Rebalance Frequency (days)", 5, 60, 20, key="w_rebal_freq")
                short_borrow_bps = float(st.slider(
                    "Short Borrow Cost (bps/yr)", 0, 500, 100, 25, key="w_short_borrow_bps",
                    help="Annualized stock-borrowing drag applied to the short leg.",
                ))
            else:
                bottom_n = int(st.session_state.get("w_bottom_n", 5))
                rebal_freq = int(st.session_state.get("w_rebal_freq", 20))
                short_borrow_bps = float(st.session_state.get("w_short_borrow_bps", 100))
            run_ic = st.toggle(
                "Information Coefficient Analysis", value=True, key="w_run_ic",
                help="Measures forward rank correlation (Spearman IC) with Newey-West HAC t-stats.",
            )
            cs_regime_scale = st.toggle(
                "Regime Exposure Scaling", value=False, key="w_cs_regime_scale",
                help="Scales gross portfolio exposure down when universe regimes turn neutral/bearish.",
            )
            selected_ticker = st.session_state.get("w_selected_ticker", list(STOCK_UNIVERSE.keys())[0])
            benchmark_choice = st.session_state.get("w_benchmark_choice", "Buy & Hold (Stock)")

        if mode in ("Single Stock", "Cross-Sectional"):
            st.markdown("##### Data Period")
            use_custom_dates = st.toggle("Custom Date Range", value=False, key="w_use_custom_dates")
            if use_custom_dates:
                default_end = date.today()
                default_start = default_end - timedelta(days=365 * 3)
                min_avail = _get_loaded_min_date(mode, selected_ticker)
                pcols = st.columns(4)
                for idx, preset_lbl in enumerate(("1Y", "3Y", "5Y", "Max")):
                    with pcols[idx]:
                        st.button(
                            preset_lbl,
                            key=f"w_date_preset_{preset_lbl.lower()}",
                            on_click=_apply_date_preset,
                            args=(preset_lbl, min_avail),
                            use_container_width=True,
                        )
                dcol1, dcol2 = st.columns(2)
                with dcol1:
                    start_dt = st.date_input("Start Date", value=default_start, key="w_start_date")
                with dcol2:
                    end_dt = st.date_input("End Date", value=default_end, key="w_end_date")
                start_date_str = start_dt.isoformat()
                end_date_str = end_dt.isoformat()
                period = st.session_state.get("w_period", "5y")
                if start_dt >= end_dt:
                    st.warning("Start Date must be earlier than End Date.")
            else:
                start_date_str = None
                end_date_str = None
                period = st.select_slider(
                    "Period", options=list(PERIOD_OPTIONS), value="5y",
                    label_visibility="collapsed", key="w_period",
                )

            st.markdown("##### Strategy Parameters")

            col_a, col_b = st.columns(2)
            with col_a:
                ma_fast = st.number_input(
                    "Fast MA", min_value=5, max_value=50, value=20, step=5, key="w_ma_fast", help="Shorter moving average window. Allowed range 5-50 (step 5); must stay strictly smaller than Slow MA.",

                )
            with col_b:
                ma_slow = st.number_input(
                    "Slow MA", min_value=20, max_value=200, value=50, step=10, key="w_ma_slow", help="Longer moving average baseline. Allowed range 20-200 (step 10); must stay strictly larger than Fast MA.",

                )

            st.markdown("###### Factor Weights")
            wt_mom = st.slider(
                "Momentum", 0.0, 2.0, 1.0, 0.1, key="w_wt_mom",
                help=FACTOR_TOOLTIPS["momentum"],
            )
            wt_mr = st.slider(
                "Mean Reversion", 0.0, 2.0, 1.0, 0.1, key="w_wt_mr",
                help=FACTOR_TOOLTIPS["mean_reversion"],
            )
            wt_vol = st.slider(
                "Volume Breakout", 0.0, 2.0, 1.0, 0.1, key="w_wt_vol",
                help=FACTOR_TOOLTIPS["volume"],
            )

            with st.expander("Risk Management", expanded=False):
                use_vol_sizing = st.toggle(
                    "Vol-Targeted Sizing", value=True, key="w_use_vol_sizing",
                    help="Scales position size inversely with 20-day realized volatility.",
                )
                if use_vol_sizing:
                    target_vol = st.slider("Target Volatility (%)", 5, 30, 15, 1, key="w_target_vol_pct") / 100
                    max_position = st.slider("Max Position (%)", 20, 100, 100, 5, key="w_max_position_pct") / 100
                else:
                    target_vol = st.session_state.get("w_target_vol_pct", 15) / 100
                    max_position = 1.0

                regime_aware = st.toggle(
                    "Regime-Aware Signals", value=True, key="w_regime_aware",
                    help="Dampens signal scores during bearish or high-volatility regimes.",
                )
                quality_filter = st.toggle(
                    "Quality Gate (Rolling Sharpe)", value=True, key="w_quality_filter",
                    help="Halves signal strength when trailing 60-day rolling Sharpe is negative.",
                )

            with st.expander("Execution & Costs", expanded=False):
                initial_capital = st.number_input("Starting Capital (₹)", value=100000, step=10000, key="w_initial_capital")
                slippage = st.number_input("Base Slippage (bps)", value=5, step=1, key="w_slippage")
                commission = st.number_input("Commission (bps)", value=10, step=1, key="w_commission")
                execution_timing = st.selectbox(
                    "Execution Timing", list(EXECUTION_TIMING_OPTIONS), key="w_execution_timing",
                    help="next_open avoids lookahead bias by filling signals on the next day's open.",
                )
                include_nse_charges = st.toggle(
                    "Include NSE Statutory Charges", value=False, key="w_include_nse_charges",
                    help="Adds Indian equity delivery STT, exchange/SEBI fees, stamp duty, and GST.",
                )
                integer_shares = st.toggle(
                    "Whole-Share Sizing (NSE Cash)", value=False, key="w_integer_shares",
                    help="Rounds trade sizes down to whole integer share quantities.",
                )
                risk_free_rate = st.slider(
                    "Risk-Free Rate (%)", 0.0, 10.0, 6.5, 0.5, key="w_risk_free_rate_pct",
                    help="Benchmark rate subtracted before computing Sharpe, Sortino, and Alpha.",
                ) / 100.0

            with st.expander("Advanced Engine & Stop Settings", expanded=False):
                use_wilder_rsi = st.toggle(
                    "Wilder EMA RSI", value=True, key="w_use_wilder_rsi",
                    help="Uses Wilder exponential smoothing (standard RSI) instead of simple averages.",
                )
                check_intraday_stops = st.toggle(
                    "Intraday Low/High Stops", value=True, key="w_check_intraday_stops",
                    help="Checks whether intraday Low breached stop levels rather than close only.",
                )
                atr_stop_mult_val = st.number_input(
                    "ATR Stop-Loss Multiplier (0=off)", min_value=0.0, max_value=6.0, value=2.5, step=0.5, key="w_atr_stop_mult",
                    help="Hard stop distance measured in multiples of 14-day Average True Range.",
                )
                trailing_stop_val = st.slider("Trailing Stop (% , 0=off)", 0, 25, 0, 1, key="w_trailing_stop_pct") / 100.0
                min_hold_days = st.number_input("Min Holding Bars", min_value=0, max_value=60, value=0, step=1, key="w_min_hold_days")
                max_hold_days_val = st.number_input("Max Holding Bars (0=off)", min_value=0, max_value=252, value=0, step=5, key="w_max_hold_days")
                exit_mc_threshold = st.number_input("MC Exit Threshold", min_value=0.90, max_value=1.10, value=1.005, step=0.005, format="%.3f", key="w_exit_mc_threshold")
                rsi_exit = st.number_input("RSI Exit Level", min_value=50, max_value=95, value=70, step=5, key="w_rsi_exit")
                mc_exit_horizon = st.number_input("MC Exit Horizon (days)", min_value=1, max_value=30, value=5, step=1, key="w_mc_exit_horizon")
                mc_exit_sims = st.number_input("MC Exit Simulations", min_value=100, max_value=2000, value=500, step=100, key="w_mc_exit_sims")
                lookback = st.number_input("Lookback Window (bars)", min_value=20, max_value=120, value=60, step=10, key="w_lookback")
                random_seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1, key="w_random_seed")

            with st.expander("Validation & Significance", expanded=False):
                run_wf = st.toggle(
                    "Walk-Forward Validation", value=False, key="w_run_wf",
                    help="Optimizes exit parameters on past slices and evaluates on unseen future folds.",
                )
                if run_wf:
                    wf_folds = st.slider("Number of Folds", 3, 8, 5, key="w_wf_folds")
                    wf_train_pct = st.slider("Train Split (%)", 50, 85, 70, 5, key="w_wf_train_pct_num") / 100.0
                    wf_objective = st.selectbox(
                        "Optimize Metric", list(WF_OBJECTIVE_OPTIONS), key="w_wf_objective",
                    )
                    wf_window_mode = st.selectbox(
                        "Window Mode",
                        list(WF_WINDOW_MODE_OPTIONS),
                        key="w_wf_window_mode",
                        help="Rolling uses a fixed-size moving window; expanding grows the training slice from the initial bar.",
                    )
                else:
                    wf_folds = int(st.session_state.get("w_wf_folds", 5))
                    wf_train_pct = st.session_state.get("w_wf_train_pct_num", 70) / 100.0
                    wf_objective = str(st.session_state.get("w_wf_objective", "sharpe"))
                    wf_window_mode = str(st.session_state.get("w_wf_window_mode", "rolling"))

                run_sig_test = st.toggle(
                    "Statistical Significance Tests", value=True, key="w_run_sig_test",
                    help="Runs block-bootstrap Sharpe confidence intervals and permutation tests for alpha.",
                )

            with st.expander("Strategy Preset (JSON)"):
                uploaded_preset = st.file_uploader("Load Preset JSON", type=["json"], key="preset_upload")
                if uploaded_preset is not None:
                    raw_bytes = uploaded_preset.getvalue()
                    upload_sig = f"{uploaded_preset.name}:{hashlib.sha256(raw_bytes).hexdigest()}"
                    if st.session_state.get("_last_uploaded_preset_sig") != upload_sig:
                        try:
                            loaded_cfg = _parse_strict_preset_json(raw_bytes)
                            validation_err = validate_preset(loaded_cfg)
                            if validation_err is not None:
                                raise ValueError(validation_err)
                            st.session_state["_last_uploaded_preset_sig"] = upload_sig
                            st.session_state.pop("_preset_error_v2", None)
                            st.session_state["_pending_preset_v2"] = loaded_cfg
                            st.session_state["_preset_notice_v2"] = "Preset JSON loaded and synced to sidebar controls."
                            st.rerun()
                        except Exception as exc:
                            st.session_state["_last_uploaded_preset_sig"] = upload_sig
                            st.session_state.pop("_preset_notice_v2", None)
                            st.session_state.pop("_pending_preset_v2", None)
                            st.session_state["_preset_error_v2"] = f"Invalid preset JSON: {exc}"
                            logger.warning(
                                "Invalid preset JSON upload (%s): %s",
                                safe_log_value(uploaded_preset.name),
                                safe_log_value(exc),
                            )
                if st.session_state.get("_preset_error_v2"):
                    st.error(st.session_state["_preset_error_v2"])
                elif st.session_state.get("_preset_notice_v2"):
                    st.caption(st.session_state["_preset_notice_v2"])

                preset_payload = {
                    "mode": mode,
                    "selected_ticker": selected_ticker,
                    "benchmark_choice": benchmark_choice,
                    "universe_preset": universe_preset,
                    "cs_universe_tickers": cs_universe_tickers,
                    "top_n": int(top_n),
                    "port_method": port_method,
                    "max_sector_pct": float(max_sector_pct),
                    "rank_buffer": int(rank_buffer),
                    "run_long_short": bool(run_long_short),
                    "bottom_n": int(bottom_n),
                    "rebal_freq": int(rebal_freq),
                    "run_ic": bool(run_ic),
                    "cs_regime_scale": bool(cs_regime_scale),
                    "period": period,
                    "use_custom_dates": bool(use_custom_dates),
                    "start_date": start_date_str,
                    "end_date": end_date_str,
                    "ma_fast": int(ma_fast),
                    "ma_slow": int(ma_slow),
                    "wt_mom": float(wt_mom),
                    "wt_mr": float(wt_mr),
                    "wt_vol": float(wt_vol),
                    "use_vol_sizing": bool(use_vol_sizing),
                    "target_vol": float(target_vol),
                    "max_position": float(max_position),
                    "regime_aware": bool(regime_aware),
                    "quality_filter": bool(quality_filter),
                    "initial_capital": float(initial_capital),
                    "slippage": int(slippage),
                    "commission": int(commission),
                    "execution_timing": execution_timing,
                    "include_nse_charges": bool(include_nse_charges),
                    "integer_shares": bool(integer_shares),
                    "risk_free_rate": float(risk_free_rate),
                    "use_wilder_rsi": bool(use_wilder_rsi),
                    "check_intraday_stops": bool(check_intraday_stops),
                    "atr_stop_mult": float(atr_stop_mult_val),
                    "trailing_stop_pct": float(trailing_stop_val),
                    "min_hold_days": int(min_hold_days),
                    "max_hold_days": int(max_hold_days_val),
                    "exit_mc_threshold": float(exit_mc_threshold),
                    "rsi_exit": int(rsi_exit),
                    "mc_exit_horizon": int(mc_exit_horizon),
                    "mc_exit_sims": int(mc_exit_sims),
                    "lookback": int(lookback),
                    "random_seed": int(random_seed),
                    "run_wf": bool(run_wf),
                    "wf_folds": int(wf_folds),
                    "wf_train_pct": float(wf_train_pct),
                    "wf_objective": wf_objective,
                    "wf_window_mode": wf_window_mode,
                    "short_borrow_bps": float(short_borrow_bps),
                    "run_sig_test": bool(run_sig_test),
                }
                st.download_button(
                    "Export Preset JSON",
                    data=json.dumps(preset_payload, indent=2).encode("utf-8"),
                    file_name=safe_filename("quantengine_preset.json"),
                    mime="application/json",
                    use_container_width=True,
                )

            run_btn = st.button("Run Strategy", use_container_width=True, type="primary")
            with st.expander("Templates & Data", expanded=False):
                if st.button("Refresh Market Data", use_container_width=True):
                    fetch_data.clear()
                    fetch_multi.clear()
                    fetch_ticker_news.clear()
                    fetch_category_news.clear()
                    st.success("Market data cache cleared. Run strategy to fetch fresh prices.")
                starter_choice = st.selectbox(
                    "Starter Template",
                    options=list(STARTER_PRESETS.keys()),
                    key="w_starter_choice",
                )
                if st.button("Load Starter Template", use_container_width=True):
                    _apply_starter_preset(starter_choice)

    # ── MAIN AREA ──
    header_col, print_col = st.columns([4, 1], vertical_alignment="center")
    with header_col:
        st.markdown('<div class="main-header">Quantitative Strategy Engine v2</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub-header">NSE Equity · Multi-Factor · Regime-Aware · Walk-Forward Validated</div>', unsafe_allow_html=True)
    with print_col:
        print_friendly = st.toggle(
            "Print-Friendly Summary",
            value=False,
            key="w_print_friendly",
            help="Hide sidebar navigation and controls for a clean, print-ready summary layout.",
        )
    if print_friendly:
        st.markdown(get_print_friendly_css(True), unsafe_allow_html=True)

    if mode == "Finance Glossary":
        handle_finance_glossary_mode(selected_category=glossary_topic)
        _render_disclaimer()
        return

    if mode == "Market News":
        handle_market_news_mode(
            category=news_category,
            custom_tickers_raw=news_tickers_raw,
            keyword_query=news_keyword,
            max_articles=news_limit,
            recency=news_recency,
        )
        _render_disclaimer()
        return

    has_single_res = (
        "results_single_v2" in st.session_state
        or st.session_state.get("results_v2", {}).get("mode") == "single"
    )
    has_cs_res = (
        "results_cs_v2" in st.session_state
        or st.session_state.get("results_v2", {}).get("mode") == "cross_sectional"
    )
    mode_has_results = has_single_res if mode == "Single Stock" else has_cs_res

    if not run_btn and not mode_has_results:
        st.markdown('<div class="section-title">Quick-Start Templates</div>', unsafe_allow_html=True)
        scols = st.columns(len(STARTER_PRESETS))
        for idx, (preset_name, preset_cfg) in enumerate(STARTER_PRESETS.items()):
            with scols[idx]:
                if st.button(f"Load: {preset_name}", use_container_width=True, key=f"starter_btn_{idx}"):
                    _apply_starter_preset(preset_name)
                st.caption(
                    f"Mode: {preset_cfg['mode']} | "
                    f"MA {preset_cfg['ma_fast']}/{preset_cfg['ma_slow']}"
                )

        with st.expander("What's New in v2", expanded=False):
            st.markdown("""<div class="explain-box-purple">
            1. <strong>Walk-Forward Validation</strong> — No more overfitting. Rolling OOS testing across multiple folds.<br>
            2. <strong>Vol-Targeted Sizing</strong> — Position size scales with realized volatility to maintain consistent risk.<br>
            3. <strong>Regime Detection</strong> — Bull/bear/neutral trend classification + volatility regime.<br>
            4. <strong>Cross-Sectional Mode</strong> — Rank the entire universe, construct weighted portfolios.<br>
            5. <strong>Statistical Significance</strong> — Bootstrap Sharpe CI + permutation test for alpha.<br>
            6. <strong>Execution Cost Model</strong> — Market impact scales with ADV (Almgren-Chriss square-root).<br>
            7. <strong>Market News & Sector Feed</strong> — Live categorized market and ticker headlines.
        </div>""", unsafe_allow_html=True)
        with st.expander(f"Available Universe ({len(STOCK_UNIVERSE)} stocks)", expanded=False):
            univ_df = pd.DataFrame([
                {
                    "Ticker": tick.replace(".NS", ""),
                    "Company": name,
                    "Sector": STOCK_SECTORS.get(tick, "Other"),
                    "Symbol": tick,
                }
                for tick, name in STOCK_UNIVERSE.items()
            ])
            st.dataframe(univ_df, use_container_width=True, hide_index=True)
        return

    one_shot_preset = st.session_state.pop("loaded_preset_v2", None) if run_btn else None
    runtime_params = _apply_preset_overrides({
        "selected_ticker": selected_ticker,
        "cs_universe_tickers": cs_universe_tickers,
        "period": period,
        "start_date": start_date_str,
        "end_date": end_date_str,
        "top_n": top_n,
        "port_method": port_method,
        "max_sector_pct": max_sector_pct,
        "rank_buffer": rank_buffer,
        "run_long_short": run_long_short,
        "bottom_n": bottom_n,
        "rebal_freq": rebal_freq,
        "short_borrow_bps": short_borrow_bps,
        "run_ic": run_ic,
        "cs_regime_scale": cs_regime_scale,
        "ma_fast": ma_fast,
        "ma_slow": ma_slow,
        "wt_mom": wt_mom,
        "wt_mr": wt_mr,
        "wt_vol": wt_vol,
        "use_vol_sizing": use_vol_sizing,
        "target_vol": target_vol,
        "max_position": max_position,
        "regime_aware": regime_aware,
        "quality_filter": quality_filter,
        "initial_capital": initial_capital,
        "slippage": slippage,
        "commission": commission,
        "execution_timing": execution_timing,
        "include_nse_charges": include_nse_charges,
        "integer_shares": integer_shares,
        "risk_free_rate": risk_free_rate,
        "use_wilder_rsi": use_wilder_rsi,
        "check_intraday_stops": check_intraday_stops,
        "atr_stop_mult": atr_stop_mult_val,
        "trailing_stop_pct": trailing_stop_val,
        "min_hold_days": min_hold_days,
        "max_hold_days": max_hold_days_val,
        "exit_mc_threshold": exit_mc_threshold,
        "rsi_exit": rsi_exit,
        "mc_exit_horizon": mc_exit_horizon,
        "mc_exit_sims": mc_exit_sims,
        "lookback": lookback,
        "random_seed": random_seed,
    }, one_shot_preset)

    # ══════════════════════════════════════════════════════════
    # SINGLE STOCK & CROSS-SECTIONAL VIEWS
    # ══════════════════════════════════════════════════════════
    if mode == "Single Stock":
        if not handle_single_stock_mode(
            runtime_params,
            run_btn=run_btn,
            run_wf=run_wf,
            wf_folds=wf_folds,
            wf_train_pct=wf_train_pct,
            wf_objective=wf_objective,
            wf_window_mode=wf_window_mode,
            run_sig_test=run_sig_test,
            benchmark_choice=benchmark_choice,
            slippage=slippage,
            commission=commission,
            random_seed=random_seed,
        ):
            return
    elif mode == "Cross-Sectional":
        if not handle_cross_sectional_mode(
            runtime_params,
            run_btn=run_btn,
            initial_capital=initial_capital,
            risk_free_rate=risk_free_rate,
            period=period,
        ):
            return

    _render_disclaimer()


if __name__ == "__main__":
    main()
