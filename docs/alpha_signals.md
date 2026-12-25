# Alpha signals

This module turns twelve research ideas into small pure calculations that a reviewer can test without market access or account access. Each score stays within a bounded range. Invalid values raise a clear error instead of quietly shaping a trade decision.

## Coverage

1. Residual momentum removes a simple factor exposure before scoring persistence.
2. Earnings drift fades a surprise as the announcement becomes older.
3. Delivery participation is compared with its normal baseline.
4. Futures basis is compared with a supplied fair basis estimate.
5. Options skew compares put and call implied volatility.
6. Intraday pairs scoring favors reversion when a spread stretches.
7. Volatility scoring compares realized and implied volatility.
8. News scoring weighs sentiment by confidence and freshness.
9. Crowding scoring penalizes crowded ownership and short positioning.
10. Regime scoring combines trend and breadth with a volatility adjustment.
11. Decay adjustment fades stale signals through a chosen half life.
12. Event scoring weighs expected impact by probability and proximity.

## Safety

These helpers never place orders. They never read credentials. They are suitable for research and paper evaluation only. A positive score is not a recommendation. Position sizing and execution controls belong in later reviewed layers.
