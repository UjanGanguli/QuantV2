# Automation batch 2

All 20 requested automations, mapped to what already existed and what this
batch adds. Existing items are not duplicated.

| # | Automation | Status |
|---|---|---|
| 1 | Pull request size labels | New: `pr-size-labels.yml`, metadata only, no checkout |
| 2 | Automatic changelog draft | New: `release-drafter.yml` plus config |
| 3 | Broken link checker | New: `link-check.yml`, offline relative links |
| 4 | Coverage comment on pull requests | New: `coverage-comment.yml`, reuses the CI artifact |
| 5 | Scheduled dependency audit | Existing: scheduled pip audit in `security-scan.yml` |
| 6 | Secret scan | New: `secret-scan.yml` with Gitleaks. Skip this file if secret scanning already runs on main |
| 7 | Container scan | New: `container-scan.yml`, Trivy filesystem and devcontainer scan |
| 8 | Stale issue reminder | Existing: `stale.yml` |
| 9 | Issue auto labels | New: `issue-triage.yml` keyword labels |
| 10 | Workflow failure issue | Existing for CodeQL and security scan, extended by `workflow-failure-issues.yml` for scheduled runs |
| 11 | Release checksum generation | Existing: SHA256SUMS in `release.yml` |
| 12 | Version consistency check | Existing tag gate, extended by `scripts/check_version_consistency.py` |
| 13 | Documentation build check | New: `scripts/check_docs.py` in `quality-automation.yml` |
| 14 | Formatting check | Existing: Ruff format check in `lint.yml` |
| 15 | Performance regression check | New: `scripts/benchmark_backtest.py` with a time budget |
| 16 | Example execution check | New: `examples/quickstart.py` run in CI |
| 17 | Data freshness check | New: weekday `data-freshness.yml` |
| 18 | Duplicate issue suggestion | New: similarity comment in `issue-triage.yml` |
| 19 | License check | New: `scripts/check_licenses.py` |
| 20 | Scheduled smoke test | New: `scripts/smoke_test.py` weekly and on pull requests |

## Labels to create once

Create these labels so label automation succeeds: `size/XS`, `size/S`,
`size/M`, `size/L`, `size/XL`, and `question`. The bug, enhancement,
documentation, ci, dependencies, and tests labels are already used by the
first automation batch.

## Safety notes

- Workflows that react to pull request or issue text never check out or
  execute that untrusted code.
- The coverage comment workflow parses the coverage artifact as plain text
  only, because the artifact is produced by pull request code.
- Every workflow uses read only permissions by default and grants write
  access only to the single job that needs it.
- Link checking is offline, so external site outages cannot fail a pull
  request.
