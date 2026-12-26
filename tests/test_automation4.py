"""Tests for the batch four repository automations."""

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "automation4.py"
SPEC = importlib.util.spec_from_file_location("automation4", SCRIPT)
automation4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(automation4)


def write(root, name, content):
    """Write one fixture file and return its path."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def test_registry_has_twenty_unique_checks():
    """The batch should expose exactly twenty named automations."""
    assert len(automation4.CHECKS) == 20
    assert len(set(automation4.CHECKS)) == 20


def test_every_check_finds_a_seeded_problem(tmp_path):
    """Each automation should report the problem it was built for."""
    write(tmp_path, "module.py", "import json\nimport os\n\n# TO" + "DO revisit\ndef run():\n    return os.getenv('QUANT_SECRET_TOKEN')\n")
    write(tmp_path, "bad.py", "def broken(:\n")
    write(tmp_path, "config.py", '"""Config."""\npassword = "123456789012345"\n')
    write(tmp_path, "README.md", "# Title\n\n### Skipped\n\n![](chart.png)\n\n[Missing](missing.md)\n")
    write(tmp_path, "requirements.txt", "requests>=2\n")
    write(tmp_path, "pyproject.toml", '[project]\ndependencies = ["requests>=2"]\n')
    write(tmp_path, ".github/workflows/ci.yml", "name: CI\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@main\n")
    write(tmp_path, "data.csv", "a,a,b\n1,2\n")
    write(tmp_path, "data.json", '{"a": 1, "a": 2}')
    notebook = {"cells": [{"cell_type": "code", "source": [], "outputs": [{"text": "x"}]}], "metadata": {}}
    write(tmp_path, "analysis.ipynb", json.dumps(notebook))
    write(tmp_path, "large.bin", b"x" * 2000001)
    write(tmp_path, "chart.png", b"\\x89PNG")
    for name, check in automation4.CHECKS.items():
        assert check(tmp_path), name


def test_clean_tree_stays_quiet(tmp_path):
    """Healthy files should not create noise in the core checks."""
    write(tmp_path, "clean.py", '"""Clean module."""\n\n\ndef run():\n    """Return one."""\n    return 1\n')
    write(tmp_path, "tests/test_clean.py", '"""Clean tests."""\n')
    write(tmp_path, "README.md", "# Title\n\n## Details\n\n![Chart](chart.png)\n")
    write(tmp_path, "chart.png", b"png")
    write(tmp_path, "data.json", '{"a": 1}')
    write(tmp_path, "data.csv", "a,b\n1,2\n")
    for name in ("python_syntax", "unused_imports", "docstring_coverage", "test_pairing", "markdown_headings", "markdown_alt_text", "markdown_internal_links", "csv_shape", "json_validity", "secret_patterns"):
        assert automation4.CHECKS[name](tmp_path) == [], name


def test_cli_can_fail_on_findings(tmp_path, capsys):
    """The command line should support report and strict modes."""
    write(tmp_path, "bad.py", "def broken(:\n")
    assert automation4.main(["python_syntax", "--root", str(tmp_path)]) == 0
    assert automation4.main(["python_syntax", "--root", str(tmp_path), "--fail-on-findings"]) == 1
    assert "Python Syntax" in capsys.readouterr().out


def test_render_caps_long_reports():
    """Long reports should stay readable in workflow summaries."""
    report = automation4.render("todo_inventory", [str(number) for number in range(105)])
    assert "Findings: 105" in report
    assert "And 5 more findings" in report
