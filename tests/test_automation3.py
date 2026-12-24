# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 QuantV2 contributors
"""Offline tests for automation batch 3 helpers."""

import hashlib
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load():
    """Load the batch 3 helper module without package imports."""
    path = ROOT / "scripts" / "automation3.py"
    spec = importlib.util.spec_from_file_location("automation3", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["automation3"] = module
    spec.loader.exec_module(module)
    return module


def test_changelog_labels():
    """Conventional titles map to release categories."""
    auto = load()
    assert auto.changelog_label("feat: add export") == "feature"
    assert auto.changelog_label("fix(data): guard empty frame") == "fix"
    assert auto.changelog_label("random title") is None


def test_issue_form_validation():
    """Valid forms pass and broken forms are reported."""
    auto = load()
    good = "name: Bug\ndescription: Report\nbody:\n  - type: textarea\n"
    assert auto.issue_form_errors("bug.yml", good) == []
    assert len(auto.issue_form_errors("bad.yml", "name: Only\n")) == 3
    assert auto.issue_form_errors("config.yml", "blank_issues_enabled: false\n") == []


def test_external_urls_and_unused_labels():
    """Urls are deduplicated and unused labels are listed."""
    auto = load()
    urls = auto.external_urls(["see https://example.com/a. and https://example.com/a"])
    assert urls == ["https://example.com/a"]
    assert auto.unused_labels(["bug", "stale", "ci"], ["Bug"]) == ["ci", "stale"]


def test_checksum_verification(tmp_path):
    """Matching assets pass and tampered assets fail."""
    auto = load()
    asset = tmp_path / "app.tar.gz"
    asset.write_bytes(b"payload")
    digest = hashlib.sha256(b"payload").hexdigest()
    assert auto.verify_checksums(tmp_path, f"{digest}  app.tar.gz\n") == []
    assert auto.verify_checksums(tmp_path, f"{'0' * 64}  app.tar.gz\n")
    assert auto.verify_checksums(tmp_path, f"{digest}  missing.zip\n")


def test_flaky_detection_and_junit():
    """Mixed outcomes across runs are flagged as flaky."""
    auto = load()
    xml = (
        '<testsuites><testsuite>'
        '<testcase classname="t" name="a"/>'
        '<testcase classname="t" name="b"><failure/></testcase>'
        "</testsuite></testsuites>"
    )
    first = auto.junit_results(xml)
    assert first == {"t::a": "passed", "t::b": "failed"}
    second = {"t::a": "passed", "t::b": "passed"}
    assert auto.flaky_tests([first, second]) == ["t::b"]


def test_coverage_trend_and_advisories():
    """Coverage, trend and advisory summaries render plainly."""
    auto = load()
    assert auto.coverage_percent({"totals": {"percent_covered": 82.5}}) == 82.5
    assert auto.coverage_percent(
        {"totals": {"covered_lines": 3, "num_statements": 4}}
    ) == 75.0
    assert "up 2.50" in auto.trend_line("Coverage", 82.5, 80.0)
    alerts = [{"security_advisory": {"severity": "high"}}]
    assert "high: 1" in auto.advisory_summary(alerts)
    assert auto.advisory_summary([]) == "No open security advisories"
