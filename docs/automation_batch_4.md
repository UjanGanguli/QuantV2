# Automation batch 4

The earlier batches concentrate on market data, research quality, delivery readiness and release hygiene. That left a quieter set of repository risks with no regular owner. This batch fills that gap with twenty small checks that read the working tree and publish a short report for each concern.

The workflow runs every check in parallel on pull requests, on pushes to the main branch, once each week and whenever a maintainer starts it by hand. Findings are report only for now because some checks will surface older debt that deserves triage rather than a blocked merge. The tests still fail the workflow when the checks themselves break. Any check can be made strict later once its report is clean.

Run the whole batch locally with `python scripts/automation4.py all` from the repository root.

## The twenty automations

1. Deferred work inventory lists every marker left in code and prose so forgotten follow ups stay visible.
2. Large file guard names files above two megabytes before repository growth becomes painful.
3. Binary inventory lists tracked binary files so each addition is a deliberate choice.
4. Python syntax compiles every Python file in memory and reports the exact line that fails.
5. Unused imports finds imported names that nothing references.
6. Docstring coverage reports public modules, classes and functions that lack a docstring.
7. Test pairing reports source modules with no similarly named test file.
8. Requirements pins reports dependencies that are not pinned to a single version.
9. Dependency overlap reports packages declared in both requirement files and project metadata.
10. Markdown headings reports skipped heading levels and repeated top level headings.
11. Markdown alternative text reports images that screen readers cannot describe.
12. Markdown internal links reports relative links whose target file does not exist.
13. Workflow permissions reports workflows that never state their token permissions.
14. Workflow action pins reports actions that follow a moving branch or carry no version.
15. Workflow timeouts reports workflows with no job timeout anywhere.
16. Secret patterns reports likely credential shapes by file and line without printing the value.
17. Environment documentation reports variables read in code that documentation never names.
18. CSV shape reports duplicate headers and rows whose field count differs from the header.
19. JSON validity reports malformed JSON and duplicate object keys.
20. Notebook hygiene reports notebooks that still carry outputs, empty cells or missing kernel metadata.

## Reading the reports

Each parallel job writes its findings to the workflow summary and keeps the same report as an artifact for fourteen days. A clean check says that nothing needs attention. A busy check caps its visible list at one hundred findings and states how many more were found, so the summary stays readable while the count stays honest.

## Making a check strict

Start with the report, clear the findings, then add the strict flag to that matrix entry in the workflow. Syntax and JSON validity are the natural first candidates because both describe files that other tools may refuse to read. Secret patterns should stay report only until a maintainer has reviewed every match, since a pattern can resemble a credential without being one.
