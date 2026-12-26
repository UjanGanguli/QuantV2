# Portfolio controls

This batch keeps portfolio construction reviewable and keeps paper trading as the default. Proposed orders are validated locally and are never sent by these helpers.

## Coverage

1. CVaR estimates average loss in the historical tail.
2. HRP allocation spreads capital across clusters and inverse variance inside clusters.
3. Black Litterman blending combines prior returns with views by confidence.
4. Turnover measures one way movement between weight vectors.
5. Liquidity caps limit target weights before normalization.
6. Tax harvest candidates list lots for human review.
7. Rebalance bands flag drift beyond a chosen threshold.
8. Execution schedules split quantity into equal slices under a participation cap.
9. Paper guard allows paper mode and blocks live mode without acknowledgement.
10. Gateway validation checks a proposed order and marks it as not sent.
11. Margin estimation adds a concentration charge.
12. Settlement planning moves by business days and skips holidays.

## Safety

Nothing here reads credentials. Nothing here sends an order. Live mode needs explicit acknowledgement in a later reviewed integration. Tax candidates need professional review before action.
