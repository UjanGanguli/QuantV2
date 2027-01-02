# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
"""Offline unit tests for strategy preset JSON parsing, validation, and atomic sync."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

import app
from quantv2.core.quant_engine import STOCK_UNIVERSE
from quantv2.core.workload_limits import get_workload_limits


def _full_valid_preset() -> dict:
    return {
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
        "use_custom_dates": True,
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
        "initial_capital": 100000.0,
        "slippage": 5,
        "commission": 10,
        "execution_timing": "next_open",
        "include_nse_charges": False,
        "integer_shares": False,
        "risk_free_rate": 0.065,
        "use_wilder_rsi": True,
        "check_intraday_stops": True,
        "atr_stop_mult": 2.5,
        "trailing_stop_pct": 0.05,
        "min_hold_days": 1,
        "max_hold_days": 60,
        "exit_mc_threshold": 1.005,
        "rsi_exit": 70,
        "mc_exit_horizon": 5,
        "mc_exit_sims": 500,
        "lookback": 60,
        "random_seed": 42,
        "run_wf": False,
        "wf_folds": 5,
        "wf_train_pct": 0.7,
        "wf_objective": "sharpe",
        "wf_window_mode": "rolling",
        "short_borrow_bps": 100.0,
        "run_sig_test": True,
    }


class _FakeUpload:
    def __init__(self, name: str, payload: bytes) -> None:
        self.name = name
        self._payload = payload

    def getvalue(self) -> bytes:
        return self._payload


def test_full_53_key_preset_validates_and_round_trips():
    preset = _full_valid_preset()
    assert len(preset) == 54
    assert set(preset.keys()) == set(app.PRESET_SCHEMA.keys())
    assert app.validate_preset(preset) is None

    # Legacy presets created before wf_window_mode remain valid.
    legacy = dict(preset)
    legacy.pop("wf_window_mode")
    assert app.validate_preset(legacy) is None

    fake_state: dict = {}
    with patch.object(app.st, "session_state", fake_state):
        err = app.sync_preset_to_session_state(preset)

    assert err is None
    assert fake_state["w_wf_window_mode"] == "rolling"
    assert fake_state["w_mode"] == "Cross-Sectional"
    assert fake_state["w_selected_ticker"] == "RELIANCE.NS"
    assert fake_state["w_universe_preset"] == "All 20 NSE Large-Cap"
    assert fake_state["w_max_sector_pct_num"] == 40
    assert fake_state["w_target_vol_pct"] == 15
    assert fake_state["w_risk_free_rate_pct"] == 6.5


def test_all_starter_presets_pass_validation():
    for name, preset in app.STARTER_PRESETS.items():
        assert app.validate_preset(preset) is None, f"Starter preset '{name}' failed validation"


@pytest.mark.parametrize(
    "field,val",
    [
        ("max_sector_pct", 0.25),
        ("max_sector_pct", 1.0),
        ("max_sector_pct", 25),
        ("max_sector_pct", 100),
        ("target_vol", 0.15),
        ("target_vol", 15),
        ("max_position", 0.20),
        ("max_position", 100),
        ("risk_free_rate", 0.0),
        ("risk_free_rate", 0.065),
        ("risk_free_rate", 6.5),
        ("trailing_stop_pct", 0.05),
        ("trailing_stop_pct", 5),
        ("wf_train_pct", 0.50),
        ("wf_train_pct", 85),
    ],
)
def test_dual_fraction_and_percent_fields_accept_valid_values(field, val):
    assert app.validate_preset({field: val}) is None


@pytest.mark.parametrize(
    "field,val",
    [
        ("max_sector_pct", 0.01),
        ("max_sector_pct", 150),
        ("target_vol", 0.02),
        ("target_vol", 2.0),
        ("target_vol", 35),
        ("max_position", 0.10),
        ("max_position", 120),
        ("risk_free_rate", 0.5),
        ("risk_free_rate", 15),
        ("trailing_stop_pct", -0.05),
        ("trailing_stop_pct", 30),
        ("wf_train_pct", 0.40),
        ("wf_train_pct", 95),
    ],
)
def test_dual_fraction_and_percent_fields_reject_out_of_range(field, val):
    err = app.validate_preset({field: val})
    assert err is not None and field in err


def test_unknown_keys_and_control_char_sanitization():
    err = app.validate_preset({"unknown_field": 1})
    assert err is not None and "unknown_field" in err

    noisy_key = "bad\r\n`key`\x1b[31m" + "x" * 60
    noisy_err = app.validate_preset({noisy_key: 1})
    assert noisy_err is not None
    assert "\r" not in noisy_err and "\n" not in noisy_err and "\x1b" not in noisy_err
    assert "`" not in noisy_err
    assert "..." in noisy_err


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"{bad json",
        b"[]",
        b'"hello"',
        b"123",
        b'{"ma_fast": NaN}',
        b'{"initial_capital": Infinity}',
        b'{"atr_stop_mult": -Infinity}',
    ],
)
def test_parse_strict_preset_json_rejects_malformed_non_dict_and_nonfinite(raw_bytes):
    with pytest.raises(ValueError):
        app._parse_strict_preset_json(raw_bytes)


def test_validate_preset_rejects_non_dict_and_non_string_keys():
    assert app.validate_preset(["not", "a", "dict"]) is not None
    assert app.validate_preset({123: 456}) is not None


@pytest.mark.parametrize(
    "payload,expected_field",
    [
        ({"top_n": "5"}, "top_n"),
        ({"top_n": None}, "top_n"),
        ({"top_n": True}, "top_n"),
        ({"top_n": False}, "top_n"),
        ({"wt_mom": True}, "wt_mom"),
        ({"run_ic": "true"}, "run_ic"),
        ({"cs_universe_tickers": "TCS.NS"}, "cs_universe_tickers"),
        ({"cs_universe_tickers": []}, "cs_universe_tickers"),
        ({"top_n": 2}, "top_n"),
        ({"top_n": 11}, "top_n"),
        ({"ma_fast": 3}, "ma_fast"),
        ({"ma_slow": 250}, "ma_slow"),
        ({"initial_capital": 500}, "initial_capital"),
        ({"slippage": -1}, "slippage"),
        ({"commission": -1}, "commission"),
        ({"atr_stop_mult": 7.0}, "atr_stop_mult"),
        ({"wf_folds": 2}, "wf_folds"),
        ({"short_borrow_bps": 600}, "short_borrow_bps"),
        ({"random_seed": -1}, "random_seed"),
        ({"mode": "Invalid Mode"}, "mode"),
        ({"benchmark_choice": "S&P 500"}, "benchmark_choice"),
        ({"universe_preset": "Nifty Top 15 (Default)"}, "universe_preset"),
        ({"port_method": "magic_weight"}, "port_method"),
        ({"period": "10y"}, "period"),
        ({"execution_timing": "prev_close"}, "execution_timing"),
        ({"wf_objective": "sortino"}, "wf_objective"),
        ({"wf_window_mode": "sliding"}, "wf_window_mode"),
        ({"selected_ticker": "BAD TICKER!"}, "selected_ticker"),
        ({"cs_universe_tickers": ["TCS.NS", ""]}, "cs_universe_tickers"),
        ({"cs_universe_tickers": ["TCS.NS", "<script>"]}, "cs_universe_tickers"),
        ({"start_date": "20250101"}, "start_date"),
        ({"start_date": "2025-13-40"}, "start_date"),
        ({"end_date": "not-a-date"}, "end_date"),
        ({"ma_fast": 50, "ma_slow": 50}, "ma_fast"),
        ({"ma_fast": 50, "ma_slow": 20}, "ma_slow"),
        ({"start_date": "2026-01-01", "end_date": "2025-01-01"}, "start_date"),
        ({"start_date": "2026-01-01", "end_date": "2026-01-01"}, "end_date"),
        ({"min_hold_days": 20, "max_hold_days": 10}, "min_hold_days"),
    ],
)
def test_validate_preset_rejects_bad_types_ranges_enums_tickers_dates_and_cross_fields(payload, expected_field):
    err = app.validate_preset(payload)
    assert err is not None
    assert expected_field in err


def test_validate_preset_accepts_special_valid_tickers_and_zero_max_hold():
    preset = {
        "selected_ticker": "M&M.NS",
        "cs_universe_tickers": ["^NSEI", "BAJAJ-AUTO.NS", "M&M.NS", "TCS.NS"],
        "min_hold_days": 10,
        "max_hold_days": 0,
        "start_date": None,
        "end_date": None,
    }
    assert app.validate_preset(preset) is None


def test_sync_and_override_are_atomic_on_invalid_preset():
    initial_state = {"w_ma_fast": 20, "w_top_n": 5}
    bad_preset = {"ma_fast": 15, "top_n": 999}
    with patch.object(app.st, "session_state", initial_state):
        err = app.sync_preset_to_session_state(bad_preset)
    assert err is not None and "top_n" in err
    assert initial_state == {"w_ma_fast": 20, "w_top_n": 5}

    initial_params = {"ma_fast": 20, "top_n": 5}
    with patch.object(app.st, "error") as mock_err:
        out = app._apply_preset_overrides(initial_params, {"ma_fast": 15, "unknown_key": 1})
    mock_err.assert_called_once()
    assert "unknown_key" in mock_err.call_args.args[0]
    assert out == {"ma_fast": 20, "top_n": 5}
    assert initial_params == {"ma_fast": 20, "top_n": 5}


def test_sync_rejects_over_limit_preset_without_mutating_state():
    limit = get_workload_limits().max_preset_tickers
    oversized_preset = {"cs_universe_tickers": [f"S{i}.NS" for i in range(limit + 1)]}
    initial_state = {"w_top_n": 5}

    with patch.object(app.st, "session_state", initial_state):
        err = app.sync_preset_to_session_state(oversized_preset)

    assert err is not None and "Too many symbols" in err
    assert initial_state == {"w_top_n": 5}


def test_apptest_invalid_preset_upload_shows_error_and_preserves_widgets():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    bad_upload = _FakeUpload(
        "bad_preset.json",
        json.dumps({"ma_fast": 10, "unknown_bad_key": 42}).encode("utf-8"),
    )
    with patch("streamlit.file_uploader", return_value=bad_upload):
        at = AppTest.from_file(str(app_path))
        at.run(timeout=20)
        assert not at.exception
        assert any("unknown_bad_key" in e.value for e in at.error)
        assert at.sidebar.number_input(key="w_ma_fast").value == 20
