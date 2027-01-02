# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Offline tests for export and download filename sanitization."""

import ast
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from quantv2.ui.views.helpers import safe_filename
from quantv2.ui.views.news import render_news_cards


@pytest.mark.parametrize(
    "raw_name",
    [
        "AAPL_2026-12-24.csv",
        "RELIANCE_top_drawdowns.csv",
        "BAJAJ-AUTO_trades.json",
        "quantengine_preset.json",
        "portfolio_equity_curve.csv",
    ],
)
def test_ordinary_export_filenames_remain_unchanged(raw_name):
    assert safe_filename(raw_name) == raw_name


@pytest.mark.parametrize(
    "malicious",
    [
        "../../etc/passwd.csv",
        "..\\..\\Windows\\System32\\config.json",
        "...hidden.csv",
        "dir/sub/../../report..csv",
        "\uff0e\uff0e\uff0fsecret.csv",
    ],
)
def test_path_separators_traversal_and_leading_dots_are_neutralized(malicious):
    cleaned = safe_filename(malicious)
    assert "/" not in cleaned
    assert "\\" not in cleaned
    assert ".." not in cleaned
    assert not cleaned.startswith(".")
    assert cleaned.endswith(".csv") or cleaned.endswith(".json")


def test_control_and_crlf_characters_are_stripped():
    cleaned = safe_filename("TCS_report\r\nContent-Type\x00\x1b[31m.csv")
    assert "\r" not in cleaned
    assert "\n" not in cleaned
    assert "\x00" not in cleaned
    assert "\x1b" not in cleaned
    assert cleaned.endswith(".csv")
    assert "TCS_report" in cleaned


@pytest.mark.parametrize(
    "reserved,expected_ext",
    [
        ("CON", ""),
        ("prn.csv", ".csv"),
        ("aux.tar.gz", ".tar.gz"),
        ("NUL . ", ""),
        ("com1.json", ".json"),
        ("LPT9..csv", ".csv"),
    ],
)
def test_windows_reserved_names_are_neutralized(reserved, expected_ext):
    cleaned = safe_filename(reserved)
    stem_head = cleaned.split(".", 1)[0].upper()
    assert stem_head not in {"CON", "PRN", "AUX", "NUL", "COM1", "LPT9"}
    if expected_ext:
        assert cleaned.endswith(expected_ext)


@pytest.mark.parametrize(
    "empty_like,default,expected",
    [
        ("", "export", "export"),
        ("   ", "export", "export"),
        (None, "fallback.csv", "fallback.csv"),
        ("../../..", "safe.json", "safe.json"),
        ("\r\n\x00\t", "export", "export"),
        ("...", "export", "export"),
    ],
)
def test_empty_and_fully_stripped_inputs_use_deterministic_fallback(empty_like, default, expected):
    assert safe_filename(empty_like, default=default) == expected


def test_unicode_inputs_and_emoji_prefixes_are_sanitized():
    assert safe_filename("caf\u00e9_r\u00e9sum\u00e9_2026.csv") == "cafe_resume_2026.csv"
    assert safe_filename("\u65e5\u672c\u8a9e.csv") == "export.csv"
    assert safe_filename("\U0001f680_chart.csv") == "chart.csv"
    assert safe_filename("\U0001f680\U0001f680.csv", default="news_feed.csv") == "news_feed.csv"


@pytest.mark.parametrize(
    "raw_name,expected_ext,max_length",
    [
        ("x" * 250 + ".csv", ".csv", 120),
        ("archive_" + "a" * 220 + ".tar.gz", ".tar.gz", 80),
        ("signals_" + "b" * 200 + ".json.gz", ".json.gz", 64),
        ("report.2026.final." + "c" * 200 + ".csv", ".csv", 50),
    ],
)
def test_very_long_names_cap_length_and_preserve_extensions(raw_name, expected_ext, max_length):
    cleaned = safe_filename(raw_name, max_length=max_length)
    assert len(cleaned) <= max_length
    assert cleaned.endswith(expected_ext)
    assert ".." not in cleaned
    assert not cleaned.startswith(".")


def test_invalid_max_length_raises_value_error():
    with pytest.raises(ValueError):
        safe_filename("report.csv", max_length=0)


def test_all_streamlit_download_buttons_use_safe_filename():
    repo_root = Path(__file__).resolve().parent.parent
    targets = [repo_root / "app.py", *sorted((repo_root / "quantv2" / "ui" / "views").glob("*.py"))]
    checked = 0
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_download = isinstance(func, ast.Attribute) and func.attr == "download_button"
            if not is_download:
                continue
            file_kw = next((kw for kw in node.keywords if kw.arg == "file_name"), None)
            assert file_kw is not None, f"Missing file_name in {path.name}:{node.lineno}"
            assert (
                isinstance(file_kw.value, ast.Call)
                and isinstance(file_kw.value.func, ast.Name)
                and file_kw.value.func.id == "safe_filename"
            ), f"Unwrapped file_name in {path.name}:{node.lineno}"
            checked += 1
    assert checked >= 15


def test_render_news_cards_sanitizes_csv_filename():
    articles = [
        {
            "title": "Market Rally",
            "link": "https://example.com/news",
            "publisher": "Desk",
            "category": "Equities",
            "published_at": "2026-12-28",
            "tone": "Positive",
            "summary": "Equities advance.",
        }
    ]
    with patch("quantv2.ui.views.news.st") as mock_st:
        mock_st.columns.side_effect = lambda spec, *a, **kw: [
            MagicMock() for _ in range(len(spec) if isinstance(spec, (list, tuple)) else int(spec))
        ]
        render_news_cards(articles, csv_filename="../../CON\r\n.csv")

    mock_st.download_button.assert_called_once()
    file_name = mock_st.download_button.call_args.kwargs["file_name"]
    assert "/" not in file_name
    assert ".." not in file_name
    assert "\r" not in file_name
    assert file_name.endswith(".csv")
    assert file_name.split(".", 1)[0].upper() != "CON"
