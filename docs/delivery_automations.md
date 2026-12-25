# Delivery automations

These checks protect releases and repository health. Production deployment requires approval and passing tests. Workflow permission checks reject write access by default.

## Coverage

1. Journey checks report missing user steps.
2. Profiler checks compare duration with a budget.
3. Format checks flag awkward paths.
4. Media checks cap size and require alt text.
5. Workflow checks require safe permissions and bounded time.
6. Dependency checks flag unpinned requirements.
7. SBOM records carry components with a digest.
8. Deployment checks gate production on approval.
9. Ruleset checks require reviews and required checks.
10. Docs checks report missing headings.
11. Credit checks require notice and license.
12. Claim checks require evidence for public claims.
13. Release checks require version and changelog and tests.
14. Health checks summarize failed areas with a score.

## Safety

The workflow uses read only contents permission and does not persist checkout credentials. Nothing here deploys by itself.
