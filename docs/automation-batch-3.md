# Automation batch 3

Fifteen further automations. Scheduled jobs live in
`automation-batch3-scheduled.yml` and run weekly, with manual dispatch.

| # | Automation | Where |
|---|---|---|
| 1 | Scheduled release draft refresh | Scheduled workflow, release drafter job |
| 2 | Contributor welcome | `contributor-welcome.yml`, first issue or pull request |
| 3 | Issue form validation | `issue-form-validation.yml` plus `scripts/automation3.py` |
| 4 | Dependency licence audit | Scheduled workflow, reuses `scripts/check_licenses.py` |
| 5 | Benchmark history | Scheduled workflow, result kept as an artifact for 90 days |
| 6 | Documentation link audit | Scheduled workflow, external links, report only |
| 7 | Pull request conflict reminder | `pr-conflict-reminder.yml`, one comment per pull request |
| 8 | Security advisory check | Scheduled workflow, open dependabot alert count |
| 9 | Example data refresh | Scheduled workflow, quickstart output artifact |
| 10 | Label cleanup | Scheduled workflow, unused label report, never deletes |
| 11 | Release asset verification | `release-asset-verification.yml`, checksum check on publish |
| 12 | Uptime check | Scheduled workflow, needs the `APP_URL` repository variable |
| 13 | Test flake report | Scheduled workflow, suite run three times, junit compared |
| 14 | Coverage trend report | Scheduled workflow, coverage artifact for 90 days |
| 15 | Changelog category labels | Release drafter autolabeler by title prefix and path |

## Setup notes

* Set the `APP_URL` repository variable to the deployed app address to
  enable the uptime check. Until then that job reports and passes.
* Labels `feature`, `fix`, `documentation`, `ci`, `tests`, and `chore`
  should exist so the autolabeler can apply them.
* The welcome workflow uses `pull_request_target` only to comment. It
  never checks out or runs pull request code.
* Label cleanup is a report. Deleting labels stays a maintainer decision.
* Link audit and advisory check report into the run summary instead of
  failing on outside outages or already known alerts.
