"""Repository hygiene automations for QuantV2 batch four.

Each check reads the working tree only. Checks return short findings and
never edit files, call the network, or print a matched secret value.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".yml", ".yaml", ".toml", ".json", ".cfg", ".ini", ".sh"}
BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".gz", ".parquet", ".pkl", ".pickle", ".db", ".sqlite", ".xlsx", ".bin", ".exe", ".dll", ".so"}
MAX_FINDINGS = 100


def files(root: Path, suffixes: set[str] | None = None) -> list[Path]:
    """Return sorted files below root, skipping generated folders."""
    found = []
    for path in root.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file() and (suffixes is None or path.suffix.lower() in suffixes):
            found.append(path)
    return sorted(found)


def rel(root: Path, path: Path) -> str:
    """Return a stable repository relative path."""
    return path.relative_to(root).as_posix()


def read(path: Path) -> str:
    """Read text without letting one odd encoding stop a check."""
    return path.read_text(encoding="utf-8", errors="ignore")


def todo_inventory(root: Path) -> list[str]:
    """List deferred work markers so they stay visible."""
    markers = ("TO" + "DO", "FIX" + "ME", "HA" + "CK", "XX" + "X")
    pattern = re.compile(r"\b(" + "|".join(markers) + r")\b")
    out = []
    for path in files(root, TEXT_SUFFIXES):
        if path.name == "automation4.py":
            continue
        for number, line in enumerate(read(path).splitlines(), 1):
            if pattern.search(line):
                out.append(f"{rel(root, path)}:{number} has a deferred work marker")
    return out


def large_files(root: Path) -> list[str]:
    """Flag files larger than two megabytes for review."""
    return [f"{rel(root, p)} is {p.stat().st_size // 1000000} MB" for p in files(root) if p.stat().st_size > 2000000]


def binary_inventory(root: Path) -> list[str]:
    """Inventory binary files so growth is deliberate."""
    out = []
    for path in files(root):
        if path.suffix.lower() in BINARY_SUFFIXES:
            out.append(f"{rel(root, path)} is a tracked binary file")
            continue
        try:
            if b"\x00" in path.read_bytes()[:8192]:
                out.append(f"{rel(root, path)} looks binary")
        except OSError:
            pass
    return out


def python_syntax(root: Path) -> list[str]:
    """Compile every Python file in memory and report syntax errors."""
    out = []
    for path in files(root, {".py"}):
        try:
            compile(read(path), str(path), "exec")
        except SyntaxError as error:
            out.append(f"{rel(root, path)}:{error.lineno} {error.msg}")
    return out


def parsed_python(root: Path) -> list[tuple[Path, ast.Module]]:
    """Parse Python files that are syntactically valid."""
    out = []
    for path in files(root, {".py"}):
        try:
            out.append((path, ast.parse(read(path))))
        except SyntaxError:
            continue
    return out


def unused_imports(root: Path) -> list[str]:
    """Report imports whose bound name is never referenced."""
    out = []
    for path, tree in parsed_python(root):
        used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        used |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [(a.asname or a.name.split('.')[0], a.name) for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
                names = [(a.asname or a.name, a.name) for a in node.names if a.name != "*"]
            else:
                continue
            for bound, original in names:
                if bound not in used:
                    out.append(f"{rel(root, path)}:{node.lineno} imports {original} without using it")
    return out


def docstring_coverage(root: Path) -> list[str]:
    """Report public modules classes and functions without docstrings."""
    out = []
    for path, tree in parsed_python(root):
        if path.name != "__init__.py" and not ast.get_docstring(tree):
            out.append(f"{rel(root, path)} module has no docstring")
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not node.name.startswith("_") and not ast.get_docstring(node):
                    out.append(f"{rel(root, path)}:{node.lineno} {node.name} has no docstring")
    return out


def test_pairing(root: Path) -> list[str]:
    """Report source modules with no similarly named test file."""
    test_names = " ".join(p.stem for p in files(root, {".py"}) if "test" in p.parts or p.stem.startswith("test_"))
    out = []
    for path in files(root, {".py"}):
        if path.name == "__init__.py" or "tests" in path.parts or "scripts" in path.parts or path.stem.startswith("test_"):
            continue
        if path.stem not in test_names:
            out.append(f"{rel(root, path)} has no similarly named test")
    return out


def requirement_lines(root: Path) -> list[tuple[Path, int, str]]:
    """Collect active lines from requirement files."""
    out = []
    for path in files(root, {".txt"}):
        if "requirement" not in path.name:
            continue
        for number, line in enumerate(read(path).splitlines(), 1):
            clean = line.strip()
            if clean and not clean.startswith("#") and not clean.startswith("-"):
                out.append((path, number, clean))
    return out


def requirements_pins(root: Path) -> list[str]:
    """Report dependencies that are not pinned to one version."""
    return [f"{rel(root, p)}:{n} {line} is not pinned with ==" for p, n, line in requirement_lines(root) if "==" not in line]


def dependency_overlap(root: Path) -> list[str]:
    """Report packages declared in both requirements and project metadata."""
    required = {re.split(r"[<>=!~\[; ]", line)[0].lower().replace("_", "-") for _, _, line in requirement_lines(root)}
    project = root / "pyproject.toml"
    if not project.exists():
        return []
    declared = {name.lower().replace("_", "-") for name in re.findall(r'"([A-Za-z0-9_.-]+)(?:[<>=!~\[])', read(project))}
    return [f"{name} is declared in requirements and pyproject.toml" for name in sorted(required & declared)]


def markdown_files(root: Path) -> list[Path]:
    """Return Markdown files in the repository."""
    return files(root, {".md"})


def markdown_headings(root: Path) -> list[str]:
    """Report skipped heading levels and repeated top level headings."""
    out = []
    for path in markdown_files(root):
        previous = 0
        top = 0
        fenced = False
        for number, line in enumerate(read(path).splitlines(), 1):
            if line.strip().startswith("```"):
                fenced = not fenced
            match = None if fenced else re.match(r"^(#{1,6})\s", line)
            if not match:
                continue
            level = len(match.group(1))
            if level == 1:
                top += 1
            if previous and level > previous + 1:
                out.append(f"{rel(root, path)}:{number} skips from heading {previous} to {level}")
            previous = level
        if top > 1:
            out.append(f"{rel(root, path)} has {top} top level headings")
    return out


def markdown_alt_text(root: Path) -> list[str]:
    """Report Markdown images with empty alternative text."""
    out = []
    for path in markdown_files(root):
        for number, line in enumerate(read(path).splitlines(), 1):
            if re.search(r"!\[\s*\]\(", line):
                out.append(f"{rel(root, path)}:{number} image has empty alternative text")
    return out


def markdown_internal_links(root: Path) -> list[str]:
    """Report relative Markdown links whose target does not exist."""
    out = []
    for path in markdown_files(root):
        for target in re.findall(r"(?<!!)\[[^\]]*\]\(([^)]+)\)", read(path)):
            clean = unquote(target.strip().strip("<>").split()[0].split("#")[0])
            if not clean or re.match(r"^(https?:|mailto:|#)", clean):
                continue
            destination = (root / clean.lstrip("/")) if clean.startswith("/") else (path.parent / clean)
            if not destination.exists():
                out.append(f"{rel(root, path)} links to missing {clean}")
    return out


def workflow_files(root: Path) -> list[Path]:
    """Return GitHub workflow files."""
    folder = root / ".github" / "workflows"
    return sorted(folder.glob("*.yml")) + sorted(folder.glob("*.yaml")) if folder.exists() else []


def workflow_permissions(root: Path) -> list[str]:
    """Report workflows without an explicit permissions block."""
    return [f"{rel(root, p)} has no explicit permissions" for p in workflow_files(root) if not re.search(r"(?m)^permissions:", read(p))]


def workflow_action_pins(root: Path) -> list[str]:
    """Report actions that follow a moving branch or no version."""
    out = []
    for path in workflow_files(root):
        for number, line in enumerate(read(path).splitlines(), 1):
            match = re.search(r"uses:\s*([^\s#]+)", line)
            if match and not match.group(1).startswith("./"):
                ref = match.group(1).rsplit("@", 1)[-1] if "@" in match.group(1) else ""
                if ref in {"", "main", "master", "latest"}:
                    out.append(f"{rel(root, path)}:{number} uses moving action {match.group(1)}")
    return out


def workflow_timeouts(root: Path) -> list[str]:
    """Report workflows with no job timeout anywhere."""
    return [f"{rel(root, p)} has no timeout" for p in workflow_files(root) if "timeout-minutes:" not in read(p)]


def secret_patterns(root: Path) -> list[str]:
    """Report likely secret shapes without printing their values."""
    patterns = {
        "cloud access key": re.compile(r"AKIA[0-9A-Z]{16}"),
        "hosted token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
        "private key": re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY"),
        "assigned credential": re.compile(r"(?i)(?:password|api[_-]?key|secret)\s*=\s*['\"][^'\"\s]{12,}['\"]"),
    }
    out = []
    for path in files(root, TEXT_SUFFIXES):
        if path.name in {"automation4.py", "test_automation4.py"}:
            continue
        for number, line in enumerate(read(path).splitlines(), 1):
            for label, pattern in patterns.items():
                if pattern.search(line):
                    out.append(f"{rel(root, path)}:{number} may contain a {label}")
    return out


def env_documentation(root: Path) -> list[str]:
    """Report environment variables that documentation never names."""
    used = set()
    for path in files(root, {".py"}):
        used |= set(re.findall(r"(?:getenv|environ\.get|environ\[)\s*\(?\s*['\"]([A-Z][A-Z0-9_]+)['\"]", read(path)))
    docs = "\n".join(read(p) for p in markdown_files(root))
    for name in (".env.example", ".env.sample"):
        if (root / name).exists():
            docs += read(root / name)
    return [f"{name} is read in code but not named in documentation" for name in sorted(used) if name not in docs]


def csv_shape(root: Path) -> list[str]:
    """Report duplicate CSV headers and rows with the wrong width."""
    out = []
    for path in files(root, {".csv"}):
        if path.stat().st_size > 5000000:
            continue
        try:
            rows = list(csv.reader(read(path).splitlines()))
        except csv.Error as error:
            out.append(f"{rel(root, path)} cannot be parsed: {error}")
            continue
        if not rows:
            out.append(f"{rel(root, path)} is empty")
            continue
        duplicates = [name for name, count in Counter(rows[0]).items() if name and count > 1]
        if duplicates:
            out.append(f"{rel(root, path)} repeats header {', '.join(duplicates)}")
        width = len(rows[0])
        for number, row in enumerate(rows[1:], 2):
            if row and len(row) != width:
                out.append(f"{rel(root, path)}:{number} has {len(row)} fields instead of {width}")
                break
    return out


def json_validity(root: Path) -> list[str]:
    """Report invalid JSON and duplicate object keys."""
    out = []
    for path in files(root, {".json"}):
        if path.stat().st_size > 5000000:
            continue
        duplicates = []

        def hook(pairs):
            """Collect duplicate keys while building each object."""
            counts = Counter(key for key, _ in pairs)
            duplicates.extend(key for key, count in counts.items() if count > 1)
            return dict(pairs)

        try:
            json.loads(read(path), object_pairs_hook=hook)
        except json.JSONDecodeError as error:
            out.append(f"{rel(root, path)}:{error.lineno} invalid JSON")
            continue
        out.extend(f"{rel(root, path)} repeats key {key}" for key in sorted(set(duplicates)))
    return out


def notebook_hygiene(root: Path) -> list[str]:
    """Report notebooks carrying outputs empty cells or no kernel."""
    out = []
    for path in files(root, {".ipynb"}):
        try:
            notebook = json.loads(read(path))
        except json.JSONDecodeError:
            out.append(f"{rel(root, path)} is not valid notebook JSON")
            continue
        cells = notebook.get("cells", [])
        if any(cell.get("outputs") for cell in cells):
            out.append(f"{rel(root, path)} still contains cell outputs")
        if any(not ''.join(cell.get("source", [])).strip() for cell in cells):
            out.append(f"{rel(root, path)} contains an empty cell")
        if not notebook.get("metadata", {}).get("kernelspec"):
            out.append(f"{rel(root, path)} has no kernel metadata")
    return out


CHECKS = {
    "todo_inventory": todo_inventory,
    "large_files": large_files,
    "binary_inventory": binary_inventory,
    "python_syntax": python_syntax,
    "unused_imports": unused_imports,
    "docstring_coverage": docstring_coverage,
    "test_pairing": test_pairing,
    "requirements_pins": requirements_pins,
    "dependency_overlap": dependency_overlap,
    "markdown_headings": markdown_headings,
    "markdown_alt_text": markdown_alt_text,
    "markdown_internal_links": markdown_internal_links,
    "workflow_permissions": workflow_permissions,
    "workflow_action_pins": workflow_action_pins,
    "workflow_timeouts": workflow_timeouts,
    "secret_patterns": secret_patterns,
    "env_documentation": env_documentation,
    "csv_shape": csv_shape,
    "json_validity": json_validity,
    "notebook_hygiene": notebook_hygiene,
}


def render(name: str, findings: list[str]) -> str:
    """Render one check as a short Markdown report."""
    title = name.replace("_", " ").title()
    lines = [f"## {title}", "", f"Findings: {len(findings)}", ""]
    lines.extend(f"* {item}" for item in findings[:MAX_FINDINGS])
    if len(findings) > MAX_FINDINGS:
        lines.append(f"* And {len(findings) - MAX_FINDINGS} more findings")
    if not findings:
        lines.append("Nothing needs attention.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Run one named check or every check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["all", *CHECKS])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fail-on-findings", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    names = list(CHECKS) if args.check == "all" else [args.check]
    reports = []
    total = 0
    for name in names:
        findings = CHECKS[name](root)
        total += len(findings)
        reports.append(render(name, findings))
    report = "\n".join(reports)
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")
    return 1 if args.fail_on_findings and total else 0


if __name__ == "__main__":
    sys.exit(main())
