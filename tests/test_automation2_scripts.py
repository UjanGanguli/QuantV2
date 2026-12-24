# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
"""Offline tests for the second automation batch helper scripts."""

import importlib.util
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    """Load a script module by file name without package imports."""
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_docs_errors(tmp_path):
    """Broken links and fences are reported, valid links pass."""
    docs = load("check_docs")
    (tmp_path / "other.md").write_text("# Other\n", encoding="utf-8")
    good = "[other](other.md)\n\n```python\nprint(1)\n```\n"
    assert docs.markdown_errors(tmp_path / "a.md", good) == []
    bad = "[missing](nope.md)\n\n```python\n"
    errors = docs.markdown_errors(tmp_path / "a.md", bad)
    assert len(errors) == 2


def test_version_consistency():
    """Matching versions pass and mismatches are reported."""
    versions = load("check_version_consistency")
    collected = versions.collect_versions(
        'version: "1.2.3"\n', '[project]\nversion = "1.2.3"\n'
    )
    assert collected == {"CITATION.cff": "1.2.3", "pyproject.toml": "1.2.3"}
    assert versions.version_errors(collected) == []
    assert versions.version_errors({"a": "1.0", "b": "2.0"})


def test_license_classification():
    """Permissive, copyleft and unknown licenses are classified."""
    licenses = load("check_licenses")
    assert licenses.classify_license("MIT License") == "allowed"
    assert licenses.classify_license("Apache Software License") == "allowed"
    assert licenses.classify_license("GNU General Public License (GPL)") == "blocked"
    assert licenses.classify_license("") == "unknown"
    assert licenses.requirement_names("pandas>=2.2\n# note\n-r other.txt\n") == ["pandas"]


def test_data_freshness_window():
    """Weekend gaps pass and stale data fails."""
    freshness = load("check_data_freshness")
    assert freshness.is_fresh(date(2026, 12, 18), date(2026, 12, 21))
    assert not freshness.is_fresh(date(2026, 12, 1), date(2026, 12, 21))
    assert freshness.age_days(date(2026, 12, 20), date(2026, 12, 21)) == 1


def test_benchmark_budget():
    """The performance guard respects its budget."""
    benchmark = load("benchmark_backtest")
    assert benchmark.within_budget(1.5, 30.0)
    assert not benchmark.within_budget(31.0, 30.0)
