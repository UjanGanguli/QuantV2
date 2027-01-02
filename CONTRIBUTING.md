# Contributing to QuantEngine v2

Thank you for your interest in contributing to QuantEngine v2.

This repository is created and owned by Ujan Ganguli with Shashank Singh serving as Core Maintainer and Code Reviewer. Every contribution helps improve open quantitative research tooling for NSE equities while respecting original authorship and project integrity.

## Governance and Attribution Safeguards

1. Creator Attribution and Copyright Integrity
   Original copyright belongs to Ujan Ganguli, see LICENSE.
   Pull requests must not alter, remove, or weaken LICENSE, NOTICE, AUTHORS.md, or CITATION.cff without explicit approval from Ujan Ganguli.

2. Inbound Contribution Licensing
   By submitting a pull request, you certify that your contribution is your own original work and agree to distribute it under the MIT License.
   Do not submit proprietary trading code, restricted market data, credentials, or third-party copyleft snippets.

## Claim an Issue

New contributors should read the [collaborator guide](docs/collaborator_guide.md) first. Comment on one issue with your plan and wait for a maintainer to confirm the claim before you begin. A maintainer can then assign the issue and add the claimed label. If plans change or work gets blocked, comment on the issue so the status stays clear for everyone.

## Development Workflow

1. Open or Pick an Issue First: Start with a GitHub Issue before writing code so maintainers can align on scope.
2. Fork and Branch: Create a descriptive feature branch.
3. Set Up Environment: Set up a virtual environment and install requirements from requirements.txt and requirements-dev.txt.
4. Code and Style Conventions: Follow Ruff configuration in pyproject.toml and maintain zero-emoji compliance.
5. Run Tests: Execute pytest and ruff check locally before opening a pull request.
6. Submit a Pull Request: Reference the linked issue and keep changes focused.
7. Co-Authorship: All collaborative contributions support git co-authorship trailers (`Co-authored-by: Name <email>`).

## Winter of Code (WOCS) Contributions

QuantV2 welcomes Winter of Code contributors. Start with an open issue labeled `wocs` plus one difficulty label: `level 1` (beginner-friendly, small and well-scoped), `level 2` (intermediate, some familiarity with the codebase expected), or `level 3` (advanced, larger design or quantitative-finance work). Pick an issue that is unassigned, has no linked pull request, and is not labeled `claimed`.

### Claiming and assignment rules

- Comment on the issue with a short plan and wait for a maintainer to confirm the claim before starting work. Do not start on an issue someone else has claimed.
- Work on one claimed issue at a time. If you are stuck or cannot finish, comment on the issue so it can be reassigned.
- Keep the pull request scoped to the claimed issue. Unrelated refactors, formatting sweeps, or drive-by changes belong in a separate issue.

### Local setup

```bash
git clone https://github.com/UjanGanguli/QuantV2.git
cd QuantV2
python -m venv .venv
# Activate the virtual environment for your shell, then:
pip install -r requirements.txt -r requirements-dev.txt
streamlit run app.py
```

### Code style and tests

- Follow the Ruff configuration in `pyproject.toml`; run `ruff check .` before pushing.
- Add or update tests for behavior changes and run `pytest` before opening a pull request. Note any test you could not run in the pull request description.
- Keep quantitative logic deterministic and covered by tests where practical; do not commit credentials, API keys, or restricted market data.

### Pull request checklist

- Reference the claimed issue (for example, `Closes #123`) and use a clear title.
- Explain what changed, why, and how you verified it (tests run, screenshots for UI changes).
- Make sure CI passes and respond to review comments; do not force-push over a review in progress without saying so.
- One pull request per issue. Duplicate or spam pull requests for the same issue may be closed without review.

## AI-Assisted Contribution Policy

AI tools may be used to help understand the codebase, draft code, or write tests, but the contributor is fully responsible for everything they submit.

- You must understand, review, and be able to explain every line you submit. Do not submit generated code you have not read and tested.
- Disclose significant AI assistance in the pull request description (for example, "Drafted with AI assistance; reviewed and tested by me").
- Do not use AI to generate low-effort or bulk pull requests, issue spam, or documentation-only churn with no real improvement. Such contributions may be closed.
- Never paste credentials, private data, or proprietary code into AI tools, and do not submit AI output that reproduces copyrighted or proprietary material.
- Maintainers may ask questions about your change; inability to explain it is grounds to request changes or close the pull request.
## Secret Scanning & Pre-Commit Setup

CI runs Gitleaks on all pull requests and pushes to `main` (`.github/workflows/secret-scan.yml`). Contributors can also enable the optional local pre-commit hook:

```bash
pip install pre-commit
pre-commit install
```

Keep local secrets in `.env` or `.streamlit/secrets.toml` (both are gitignored; example templates such as `.env.example` remain trackable). If a real credential is ever committed or flagged:

1. **Revoke and rotate the credential immediately** at the provider.
2. Clean the commit or repository history as needed before pushing or re-opening a PR.
