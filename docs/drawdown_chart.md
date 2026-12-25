# Reading the drawdown chart

The drawdown chart shows how far the equity curve sits below its highest point so far, at each bar. It is a picture of the worst point of a fall, not of the return over the whole run.

## What the line means

For each bar, QuantV2 works out:

```text
drawdown = (equity / highest equity so far - 1) x 100
```

The value is a percentage and it is never above zero:

- **0%** means equity is at a new high. There is no fall to recover from at that bar.
- **Below 0%** means equity is under its earlier peak. For example, -10% means equity would have to rise by about 11.1% from there to get back to the peak, because the rise is measured from the lower value.
- The **lowest point** of a dip is the trough. The most negative value on the whole chart is the maximum drawdown for the run.

## Peak, trough and recovery

Each fall has three dates:

1. **Peak:** the last bar at the high before equity fell below it.
2. **Trough:** the lowest bar in that fall, where the drawdown is most negative.
3. **Recovery:** the first later bar where equity gets back to the peak and the drawdown returns to 0%. If the chart ends below zero, that fall has not recovered in the period shown.

The top drawdown episodes table lists the deepest falls with their peak, trough and recovery dates, the depth as a percentage, and the duration in bars.

## Worked example

Suppose equity rises to 120, falls to 96, then climbs back to 120.

- At 120, the drawdown is 0%.
- At 96, the drawdown is `(96 / 120 - 1) x 100 = -20%`.
- Getting back from 96 to 120 needs a 25% rise, not a 20% rise.
- The date equity reaches 120 again is the recovery date. The time from the first 120 to that date is the full length of the episode, including the climb back.

## What to look for

- **Depth:** how far equity fell from its peak. A deeper fall needs a larger percentage rise to recover.
- **Duration:** how many bars equity spent below the peak. A shallow fall that lasts a long time can matter as much as a short, deep one.
- **Recovery:** whether the line returns to 0%, and how long the climb back takes after the trough.
- **Shape:** a smooth slide, a sharp drop, and repeated dips that never quite recover tell different stories, even when the deepest point is the same.

Compare depth and duration together, and read the chart beside the equity curve. The drawdown chart alone does not show whether the run made money overall.
