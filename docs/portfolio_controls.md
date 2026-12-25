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

## Turnover in plain language

Turnover is how much of the portfolio you would trade to move from the weights you hold now to the target weights. It is a fraction between 0 and 1, so 0.10 means trading about 10% of the portfolio value one way.

For example, moving from 60% in one holding and 40% in another to 50% in each means selling 10% of the first and buying 10% of the second. The app reports that as turnover of 0.10, not 0.20, because it counts the one way movement and does not double count the sale and the matching purchase.

Higher turnover means more trading to reach the target. Lower turnover means the target is closer to what you already hold. Turnover by itself does not say whether a change is worth making, because it does not include costs, taxes or expected benefit.
