# Where the gap to holding came from · December 27, 2026

Separated ridge earned **49.26% against 56.45% for holding**. Its daytime
advantage fell short of the overnight gap even before dividends and costs.
The ETF result was better than holding by 2.09 points. Stocks trailed by
8.88 points. These are cumulative results on reused training dates.

## Matched paths

Each row averages the same 22 stocks and four broad ETFs from January 2,
2018 through December 2, 2020. Each account started with $100,000. Learned
models average seeds 11, 23 and 37. All columns after net are differences
from holding in percentage points, rounded independently.

| Predictor | Net | Overnight | Day with fills | Dividends | Costs | Total gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always long with mandatory exits | 43.28% | −10.64 | +0.59 | −0.39 | −2.74 | −13.18 |
| [One-session ridge](../holding-horizon-2026-12-26/README.md) | 44.14% | −19.07 | +10.20 | −1.08 | −2.36 | −12.31 |
| [Separated ridge](../eligible-carry-2026-12-25/README.md) | 49.26% | −18.78 | +16.79 | −2.83 | −2.38 | −7.19 |
| [EMA/SMI](../ema-smi-2026-12-27/README.md) | 48.38% | −16.39 | +11.80 | −1.12 | −2.37 | −8.07 |
| [SwingTrend](../swingtrend-2026-12-27/README.md) | 47.10% | −16.23 | +10.26 | −0.95 | −2.44 | −9.36 |
| Separated, stocks only | 49.26% | −18.17 | +14.70 | −3.00 | −2.41 | −8.88 |
| Separated, ETFs only | 49.24% | −22.10 | +28.25 | −1.87 | −2.19 | +2.09 |

## Exposure and timing

For separated ridge, the signed share count averaged 62.4% of the
passive share count overnight. The average exposure difference accounted
for −20.83 points and the variation around that average added 2.06.
Daytime exposure averaged 65.3%. Its corresponding contributions were
−3.38 and +20.37 points, with later exits adding −0.20 points. Timing
includes the effects of compounding, changing equity and short positions.
It cannot establish forecasting skill.

Of 735 nights, the average account spent 273.2 flat following cash
requests (−10.26 points), 16.1 after holding limits (−3.64), 4.3 after
stops (−4.09) and 0.1 after targets (−0.02). These effects are already
in the overnight column. Keeping a position could also have changed
daytime losses, subsequent fills, costs and risk.

Shorts contributed +4.19 points overall for separated ridge. Of the two
declining stocks, 1, 2 and 1 had positive total and short returns across
its three seeds. None did for the other three predictors. Future declines
are used only for reporting. The original gates and drawdowns stand.

## Reproduction

The [accounting method](../../docs/pnl-bridge.md#relative-share-counts)
reproduced all 13 complete path hashes and holding controls twice,
covering 248,768 symbol sessions per pass. The [compact evidence](diagnostic.json)
retains each seed, group and evaluation identity. No fit, changed action,
selection, later data or Colab usage. No temporary artifacts to remove.
Test the effect of cash availability separately before considering new fits.
