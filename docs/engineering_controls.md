# Engineering controls

This batch adds small guards for packages and models and services. It also adds a focused workflow that runs the improvement tests that exist on a branch and expands naturally after related batches merge.

## Coverage

1. Package metadata validation checks name and version and license.
2. Model records carry metrics with a deterministic digest.
3. Property checks verify bounds across generated examples.
4. Golden comparison reports snapshot mismatches clearly.
5. Mutation scoring shows the share of mutants killed.
6. Performance budgets classify measured duration.
7. Job retry plans use capped exponential delays.
8. API envelopes carry status and request identity.
9. Observability records redact secret looking fields.
10. Chaos plans require a small blast radius and stay unapproved.
11. Supply chain checks flag unpinned requirements.
12. Browser smoke plans require HTTPS and safe paths.

## Safety

The workflow uses read only contents permission. It does not persist checkout credentials. Chaos plans are records for review and never run experiments by themselves.
