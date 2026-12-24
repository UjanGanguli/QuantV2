# SPDX-License-Identifier: MIT
"""Fail when a direct dependency declares a non-permissive license."""

from __future__ import annotations

import re
import sys
from importlib import metadata
from pathlib import Path

ALLOWED = (
    "mit",
    "bsd",
    "apache",
    "isc",
    "psf",
    "python software foundation",
    "mpl",
    "mozilla",
    "zlib",
    "unlicense",
    "cc0",
)
BLOCKED = ("agpl", "lgpl", "gpl", "proprietary", "commercial")


def classify_license(value: str) -> str:
    """Classify license text as allowed, blocked, or unknown."""
    text = value.lower()
    if any(term in text for term in BLOCKED):
        return "blocked"
    if any(term in text for term in ALLOWED):
        return "allowed"
    return "unknown"


def requirement_names(text: str) -> list[str]:
    """Extract package names from a requirements file."""
    names = []
    for line in text.splitlines():
        clean = line.split("#", 1)[0].strip()
        if not clean or clean.startswith("-"):
            continue
        match = re.match(r"([A-Za-z0-9_.-]+)", clean)
        if match:
            names.append(match.group(1))
    return names


def declared_license(info: metadata.PackageMetadata) -> str:
    """Return concise declared license metadata for a package."""
    expression = info.get("License-Expression")
    if expression:
        return expression
    classifiers = [
        classifier.rsplit("::", 1)[-1].strip()
        for classifier in info.get_all("Classifier") or []
        if classifier.startswith("License ::")
    ]
    if classifiers:
        return " ".join(classifiers)
    license_text = (info.get("License") or "").strip()
    if len(license_text) <= 200:
        return license_text
    return license_text.splitlines()[0].strip()


def license_errors(names: list[str]) -> list[str]:
    """Return errors for packages with blocked or unknown licenses."""
    errors = []
    for name in names:
        try:
            info = metadata.metadata(name)
        except metadata.PackageNotFoundError:
            errors.append(f"{name}: not installed, cannot verify license")
            continue
        declared = declared_license(info)
        verdict = classify_license(declared)
        if verdict != "allowed":
            errors.append(
                f"{name}: license is {verdict} "
                f"({declared[:120] or 'not declared'})"
            )
    return errors


def main() -> int:
    """Check direct runtime and development dependencies."""
    root = Path(__file__).resolve().parents[1]
    names: list[str] = []
    for filename in ("requirements.txt", "requirements-dev.txt"):
        path = root / filename
        if path.exists():
            names.extend(requirement_names(path.read_text(encoding="utf-8")))
    errors = license_errors(sorted(set(names)))
    if errors:
        print("\n".join(errors))
        return 1
    print(f"License check passed for {len(set(names))} direct dependencies")
    return 0


if __name__ == "__main__":
    sys.exit(main())
