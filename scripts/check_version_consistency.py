# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
"""Check version fields agree across CITATION.cff and pyproject.toml."""

from __future__ import annotations

import re
import sys
from pathlib import Path

CITATION_VERSION = re.compile(r"^version:\s*[\"']?([^\"'\s]+)[\"']?\s*$", re.MULTILINE)
PROJECT_VERSION = re.compile(r"^version\s*=\s*[\"']([^\"']+)[\"']", re.MULTILINE)


def collect_versions(citation_text: str, pyproject_text: str) -> dict[str, str]:
    """Extract declared versions, ignoring tool target versions."""
    versions = {}
    match = CITATION_VERSION.search(citation_text)
    if match:
        versions["CITATION.cff"] = match.group(1).lstrip("v")
    section = pyproject_text.split("[project]", 1)
    if len(section) == 2:
        match = PROJECT_VERSION.search(section[1].split("[", 1)[0])
        if match:
            versions["pyproject.toml"] = match.group(1).lstrip("v")
    return versions


def version_errors(versions: dict[str, str]) -> list[str]:
    """Return an error when declared versions disagree."""
    if len(set(versions.values())) > 1:
        detail = ", ".join(f"{name}={value}" for name, value in sorted(versions.items()))
        return [f"Version mismatch: {detail}"]
    return []


def main() -> int:
    """Validate versions in the repository root."""
    root = Path(__file__).resolve().parents[1]
    citation_path = root / "CITATION.cff"
    pyproject_path = root / "pyproject.toml"
    citation = citation_path.read_text(encoding="utf-8") if citation_path.exists() else ""
    pyproject = pyproject_path.read_text(encoding="utf-8") if pyproject_path.exists() else ""
    versions = collect_versions(citation, pyproject)
    errors = version_errors(versions)
    if errors:
        print("\n".join(errors))
        return 1
    print(f"Version consistency passed: {versions or 'no version fields declared yet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
