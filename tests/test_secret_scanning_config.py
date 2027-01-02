# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Offline tests for secret scanning CI workflow, pre-commit config, and gitignore coverage."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_secret_scan_workflow_is_least_privilege_and_pinned():
    wf_path = REPO_ROOT / ".github" / "workflows" / "secret-scan.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    on_cfg = wf.get("on") or wf.get(True)
    assert "pull_request" in on_cfg
    assert "push" in on_cfg
    assert wf.get("permissions") == {"contents": "read"}

    steps = wf["jobs"]["gitleaks"]["steps"]
    gitleaks_step = next(s for s in steps if "gitleaks" in str(s.get("uses", "")))
    assert "@" in gitleaks_step["uses"]
    ref = gitleaks_step["uses"].split("@", 1)[1].split()[0]
    assert len(ref) == 40


def test_pre_commit_config_has_pinned_gitleaks_hook():
    cfg_path = REPO_ROOT / ".pre-commit-config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    repos = cfg.get("repos", [])
    gitleaks_repo = next(r for r in repos if "gitleaks" in r.get("repo", ""))
    assert gitleaks_repo["rev"].startswith("v")
    hook_ids = [h["id"] for h in gitleaks_repo.get("hooks", [])]
    assert "gitleaks" in hook_ids


def test_gitignore_covers_secret_files_and_allows_examples():
    lines = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in (
        ".env",
        ".env.*",
        "!.env.example",
        ".streamlit/secrets.toml",
        "!.streamlit/secrets.toml.example",
        "*.pem",
        "*.key",
        "*.local.toml",
    ):
        assert required in lines, f"Missing {required} in .gitignore"


def test_contributing_documents_precommit_and_rotate_first_response():
    text = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8").lower()
    assert "pre-commit" in text
    assert "revoke" in text and "rotate" in text
