# Data controls

This batch supports point in time research and auditable records. It helps reviewers ask what was known and when it was known and whether a later restatement changed the story.

## Coverage

1. Membership lookup returns symbols that belonged on a chosen date.
2. Reconciliation reports every mismatch between two snapshots.
3. Ledger entries chain each payload to the prior digest.
4. ISIN validation checks shape and check digit.
5. Contract roll logic uses expiry distance and relative liquidity.
6. Anomaly scoring uses a robust distance from history.
7. Consensus revision scoring weighs change by analyst coverage.
8. Lake partitions use a deterministic date path.
9. Calendar logic lists business days and skips supplied holidays.
10. Restatement diffs show changed values between snapshots.
11. Freshness status compares age with a stated limit.
12. Lineage records name sources and transforms with a digest.

## Safety

These helpers never place orders. They never read credentials. They work on supplied records only. Missing history should stop research rather than invite a quiet substitute.
