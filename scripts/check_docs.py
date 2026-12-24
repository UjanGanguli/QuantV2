# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
"""Validate Markdown files: balanced code fences and internal links."""

from __future__ import annotations

import re
import sys
from pathlib import Path

LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def markdown_errors(path: Path, text: str) -> list[str]:
    """Return structural errors for one Markdown document."""
    errors = []
    if text.count("```") % 2:
        errors.append(f"{path}: unbalanced code fence")
    for target in LINK_PATTERN.findall(text):
        clean = target.strip().strip("<>").split("#", 1)[0].split(" ", 1)[0]
        if not clean or clean.startswith(("http://", "https://", "mailto:")):
            continue
        if not (path.parent / clean).resolve().exists():
            errors.append(f"{path}: broken internal link {clean}")
    return errors


def main(root: Path | None = None) -> int:
    """Check every Markdown file under the repository root."""
    base = root or Path(__file__).resolve().parents[1]
    errors: list[str] = []
    files = [p for p in base.rglob("*.md") if ".git" not in p.parts]
    for path in sorted(files):
        errors.extend(markdown_errors(path, path.read_text(encoding="utf-8")))
    if errors:
        print("\n".join(errors))
        return 1
    print(f"Documentation check passed for {len(files)} Markdown files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
