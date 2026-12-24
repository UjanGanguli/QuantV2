# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 QuantV2 contributors
"""Pure helpers and small command line checks for automation batch 3."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlparse

URL_RE = re.compile(r"https?://[^\s)>\]\"']+")
TITLE_LABELS = (
    (r"^feat(\(.+\))?:", "feature"),
    (r"^fix(\(.+\))?:", "fix"),
    (r"^docs(\(.+\))?:", "documentation"),
    (r"^(ci|build)(\(.+\))?:", "ci"),
    (r"^test(\(.+\))?:", "tests"),
    (r"^chore(\(.+\))?:", "chore"),
)


def changelog_label(title: str) -> str | None:
    """Map a conventional pull request title to a changelog label."""
    lowered = title.strip().lower()
    for pattern, label in TITLE_LABELS:
        if re.match(pattern, lowered):
            return label
    return None


def issue_form_errors(name: str, text: str) -> list[str]:
    """Validate the required top level keys of an issue form."""
    if name == "config.yml":
        return (
            []
            if "blank_issues_enabled" in text or "contact_links" in text
            else ["config.yml: expected blank_issues_enabled or contact_links"]
        )
    errors = []
    for key in ("name:", "description:", "body:"):
        if not re.search(rf"^{re.escape(key)}", text, re.MULTILINE):
            errors.append(f"{name}: missing {key[:-1]}")
    if "type:" not in text:
        errors.append(f"{name}: body has no field type")
    if "\t" in text:
        errors.append(f"{name}: tabs are not valid YAML indentation")
    return errors


def external_urls(texts: list[str]) -> list[str]:
    """Return sorted unique external urls, trimming sentence punctuation."""
    found = set()
    for text in texts:
        for url in URL_RE.findall(text):
            clean = url.rstrip(".,;:")
            if urlparse(clean).netloc:
                found.add(clean)
    return sorted(found)


def unused_labels(all_labels: list[str], used_labels: list[str]) -> list[str]:
    """Labels present in the repository but unused on open items."""
    used = {label.lower() for label in used_labels}
    return sorted(label for label in all_labels if label.lower() not in used)


def verify_checksums(directory: Path, sums_text: str) -> list[str]:
    """Verify sha256sum formatted entries against files in a directory."""
    errors = []
    for line in sums_text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"unparsable checksum line: {line[:80]}")
            continue
        expected, filename = parts[0].lower(), parts[1].lstrip("*").strip()
        target = directory / Path(filename).name
        if not target.exists():
            errors.append(f"{filename}: missing asset")
            continue
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if digest != expected:
            errors.append(f"{filename}: checksum mismatch")
    return errors


def flaky_tests(runs: list[dict[str, str]]) -> list[str]:
    """Tests that passed in one run and failed in another."""
    outcomes: dict[str, set[str]] = {}
    for run in runs:
        for name, result in run.items():
            outcomes.setdefault(name, set()).add(result)
    return sorted(name for name, seen in outcomes.items() if "passed" in seen and seen - {"passed"})


def junit_results(text: str) -> dict[str, str]:
    """Map junit test case names to passed, failed, error or skipped."""
    root = ET.fromstring(text)
    results = {}
    for case in root.iter("testcase"):
        name = f"{case.get('classname', '')}::{case.get('name', '')}"
        if case.find("failure") is not None:
            results[name] = "failed"
        elif case.find("error") is not None:
            results[name] = "error"
        elif case.find("skipped") is not None:
            results[name] = "skipped"
        else:
            results[name] = "passed"
    return results


def coverage_percent(data: dict) -> float:
    """Read total coverage percent from coverage.py JSON output."""
    totals = data.get("totals", {})
    if "percent_covered" in totals:
        return float(totals["percent_covered"])
    covered = float(totals.get("covered_lines", 0))
    statements = float(totals.get("num_statements", 0))
    return round(100.0 * covered / statements, 2) if statements else 0.0


def trend_line(label: str, current: float, previous: float | None) -> str:
    """One line summary comparing a metric with its previous value."""
    if previous is None:
        return f"{label}: {current:.2f} (no previous value recorded)"
    delta = current - previous
    arrow = "up" if delta > 0 else "down" if delta < 0 else "flat"
    return f"{label}: {current:.2f} ({arrow} {abs(delta):.2f} from {previous:.2f})"


def advisory_summary(alerts: list[dict]) -> str:
    """Summarise open dependabot alerts by severity."""
    counts: dict[str, int] = {}
    for alert in alerts:
        severity = alert.get("security_advisory", {}).get("severity") or alert.get("severity") or "unknown"
        counts[severity] = counts.get(severity, 0) + 1
    if not counts:
        return "No open security advisories"
    parts = ", ".join(f"{key}: {counts[key]}" for key in sorted(counts))
    return f"Open security advisories ({parts})"


def main(argv: list[str]) -> int:
    """Dispatch small checks used by the batch 3 workflows."""
    if not argv:
        print("usage: automation3.py <issue-forms|urls|checksums|flaky|coverage> ...")
        return 2
    command, args = argv[0], argv[1:]
    root = Path(__file__).resolve().parents[1]
    if command == "issue-forms":
        errors: list[str] = []
        folder = root / ".github" / "ISSUE_TEMPLATE"
        for path in sorted(folder.glob("*.yml")):
            errors.extend(issue_form_errors(path.name, path.read_text(encoding="utf-8")))
        print("\n".join(errors) if errors else "Issue forms look valid")
        return 1 if errors else 0
    if command == "urls":
        texts = [
            path.read_text(encoding="utf-8", errors="ignore") for path in root.rglob("*.md") if ".git" not in path.parts
        ]
        print("\n".join(external_urls(texts)))
        return 0
    if command == "checksums" and args:
        folder = Path(args[0])
        sums = next(folder.glob("*SHA256SUMS*"), None) or next(folder.glob("*sha256*"), None)
        if sums is None:
            print("No checksum file found among release assets")
            return 1
        errors = verify_checksums(folder, sums.read_text(encoding="utf-8"))
        print("\n".join(errors) if errors else "Release asset checksums verified")
        return 1 if errors else 0
    if command == "flaky" and args:
        runs = [junit_results(Path(arg).read_text(encoding="utf-8")) for arg in args]
        flakes = flaky_tests(runs)
        print("\n".join(flakes) if flakes else "No flaky tests across runs")
        return 0
    if command == "coverage" and args:
        data = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        print(trend_line("Coverage percent", coverage_percent(data), None))
        return 0
    print(f"unknown command: {command}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
