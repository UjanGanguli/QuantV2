# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
"""Validate pinned Streamlit server and browser defaults in .streamlit/config.toml."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

from quantv2.core.quant_engine import STOCK_UNIVERSE

CONFIG_PATH = Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml"
FORBIDDEN_KEY_SUBSTRINGS = ("password", "token", "secret", "api_key", "apikey", "credential")


def _load_config() -> dict:
    with CONFIG_PATH.open("rb") as fh:
        return tomllib.load(fh)


def _iter_keys(mapping: dict):
    for key, value in mapping.items():
        yield key
        if isinstance(value, dict):
            yield from _iter_keys(value)


def test_streamlit_config_pinned_defaults():
    cfg = _load_config()

    assert isinstance(cfg.get("theme"), dict) and cfg["theme"], "[theme] section must remain configured"

    server = cfg["server"]
    assert server["headless"] is True
    assert server["enableCORS"] is True
    assert server["enableXsrfProtection"] is True
    assert server["enableWebsocketCompression"] is False

    max_upload = server["maxUploadSize"]
    assert type(max_upload) is int
    assert max_upload == 1

    max_message = server["maxMessageSize"]
    assert type(max_message) is int
    assert 1 <= max_message <= 20

    browser = cfg["browser"]
    assert browser["gatherUsageStats"] is False


def test_streamlit_config_contains_no_secret_keys():
    cfg = _load_config()
    bad_keys = [
        key for key in _iter_keys(cfg) if any(term in key.lower() for term in FORBIDDEN_KEY_SUBSTRINGS)
    ]
    assert not bad_keys, f"Unexpected secret-like keys in .streamlit/config.toml: {bad_keys}"


def test_preset_json_fits_well_under_max_upload_size():
    cfg = _load_config()
    max_upload_bytes = cfg["server"]["maxUploadSize"] * 1024 * 1024

    preset_payload = {
        "mode": "Cross-Sectional",
        "selected_ticker": "RELIANCE.NS",
        "benchmark_choice": "Nifty 50 (^NSEI)",
        "universe_preset": "All 20 NSE Large-Cap",
        "cs_universe_tickers": list(STOCK_UNIVERSE.keys()),
        "top_n": 5,
        "port_method": "risk_parity",
        "max_sector_pct": 0.4,
        "rank_buffer": 2,
        "run_long_short": True,
        "bottom_n": 5,
        "rebal_freq": 20,
        "run_ic": True,
        "cs_regime_scale": True,
        "period": "5y",
        "use_custom_dates": False,
        "start_date": "2021-01-01",
        "end_date": "2026-01-01",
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
        "initial_capital": 1000000.0,
        "slippage": 5,
        "commission": 3,
        "execution_timing": "next_open",
        "include_nse_charges": True,
        "integer_shares": True,
        "risk_free_rate": 0.065,
        "use_wilder_rsi": True,
        "check_intraday_stops": True,
        "atr_stop_mult": 2.5,
        "trailing_stop_pct": 0.08,
        "min_hold_days": 1,
        "max_hold_days": 60,
        "exit_mc_threshold": 0.35,
        "rsi_exit": 75,
        "mc_exit_horizon": 20,
        "mc_exit_sims": 500,
        "lookback": 252,
        "random_seed": 42,
        "run_wf": False,
        "wf_folds": 3,
        "wf_train_pct": 0.7,
        "wf_objective": "sharpe",
        "short_borrow_bps": 100.0,
        "run_sig_test": False,
    }
    encoded = json.dumps(preset_payload, indent=2).encode("utf-8")
    assert len(encoded) < max_upload_bytes * 0.05
