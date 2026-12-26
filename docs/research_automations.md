# Research automations

These checks fail closed. A failed check should stop promotion and invite review rather than trigger a quiet retry with weaker rules.

## Coverage

1. Golden checks compare actual and expected snapshots.
2. Leakage checks require features to precede labels.
3. Decay checks measure remaining signal strength.
4. Overfitting checks limit the training and test gap.
5. Reproducibility records carry seed and parameter digest.
6. Universe checks reject duplicates and tiny universes.
7. Calendar checks reject weekends and holidays.
8. Provider checks require healthy and fresh status.
9. News checks weigh confidence and freshness.
10. Cost checks require positive net return after costs.
11. Capacity checks cap participation in daily value.
12. Stress checks cap modeled loss.
13. Visual checks require useful size and alt text.
14. Accessibility checks require contrast and labels.

## Safety

The workflow uses read only contents permission and does not persist checkout credentials. Nothing here places orders or reads account secrets.
