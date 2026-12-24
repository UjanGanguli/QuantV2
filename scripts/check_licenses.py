"""Fail when a direct dependency declares a non permissive license."""

from __future__ import annotations

import re
import sys
from importlib import metadata
from pathlib import Path

ALLOWED = ("mit", "bsd", "apache", "isc", "psf", "python software foundation", "mpl", "mozilla")
BLOCKED = ("gpl", "agpl", "lgpl", "proprietary", "commercial")


def classify_license(value: str) -> str:
    """Classify license text as allowed, blocked or unknown."""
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


def license_errors(names: list[str]) -> list[str]:
    """Return errors for installed packages with unsuitable licenses."""
    errors = []
    for name in names:
        try:
            info = metadata.metadata(name)
        except metadata.PackageNotFoundError:
            errors.append(f"{name}: not installed, cannot verify license")
            continue
        declared = " ".join(
            filter(None, [info.get("License"), " ".join(info.get_all("Classifier") or [])])
        )
        verdict = classify_license(declared)
        if verdict != "allowed":
            errors.append(f"{name}: license is {verdict} ({declared[:120] or 'not declared'})")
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
