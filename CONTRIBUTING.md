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

## Secret Scanning & Pre-Commit Setup

CI runs Gitleaks on all pull requests and pushes to `main` (`.github/workflows/secret-scan.yml`). Contributors can also enable the optional local pre-commit hook:

```bash
pip install pre-commit
pre-commit install
```

Keep local secrets in `.env` or `.streamlit/secrets.toml` (both are gitignored; example templates such as `.env.example` remain trackable). If a real credential is ever committed or flagged:

1. **Revoke and rotate the credential immediately** at the provider.
2. Clean the commit or repository history as needed before pushing or re-opening a PR.
