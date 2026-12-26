# Frozen models on 85 additional stocks · December 26, 2026

**Separated ridge earned 36.43% versus 30.14% for holding.** The one-session
model earned 29.14%. Both trailed holding on the original 22 stocks.
The two panels share dates and the comparison was retrospective. No model
advanced to trading or independent confirmation.

![Monthly returns on both panels](returns.png)

## What counted as a win?

For each stock, average its three simulated net returns, then compare
that average with the return from holding that stock. Each account
starts with $100,000. Results cover January 2, 2018 through December 2,
2020, including costs. Returns are cumulative. Drawdown averages each
account's maximum drawdown.

| Panel | Model | Net | Holding | Drawdown | Profitable | Beat holding | Beat in all seeds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original stocks | One-session | 45.25% | 58.15% | −35.60% | 20/22 | 10/22 | 7/22 |
| Original stocks | Separated | 49.26% | 58.15% | −35.70% | 20/22 | 9/22 | 8/22 |
| Original ETFs | One-session | 38.07% | 47.15% | −38.03% | 4/4 | 1/4 | 1/4 |
| Original ETFs | Separated | 49.24% | 47.15% | −33.29% | 4/4 | 3/4 | 2/4 |
| Additional stocks | One-session | 29.14% | 30.14% | −43.06% | 62/85 | 43/85 | 20/85 |
| Additional stocks | Separated | 36.43% | 30.14% | −42.43% | 70/85 | 51/85 | 32/85 |

## How much did the seed matter?

The additional stocks had a mean holding drawdown of −43.10%. The
last column counts stocks with a net gain and a positive short
contribution among the 24 stocks that declined. Counts and exit-fill
statistics in each row are for a single seed.

| Model | Seed | Net | Drawdown | Mean costs | Profitable | Beat holding | Winning exit fills | Positive with short gains |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One-session | 11 | 23.91% | −43.84% | $2,363 | 59 | 37 | 53.56% | 3 |
| One-session | 23 | 33.00% | −41.88% | $2,259 | 66 | 48 | 55.11% | 3 |
| One-session | 37 | 30.51% | −43.45% | $2,322 | 62 | 39 | 54.78% | 2 |
| Separated | 11 | 29.05% | −43.33% | $2,402 | 63 | 44 | 52.52% | 8 |
| Separated | 23 | 36.97% | −42.62% | $2,223 | 66 | 49 | 55.40% | 10 |
| Separated | 37 | 43.27% | −41.35% | $2,482 | 73 | 51 | 56.99% | 12 |

Pooled across seeds, separated ridge won 144 of 255 stock comparisons
and 54.94% of exit fills. One-session ridge won 124 of 255 and 54.47%
of exit fills. Partial exits count separately. Exit diagnostics exclude
entry fees. See [the measurement guide](../../docs/stock-transfer.md).

## Why the stock mix matters

The 85 stocks included 24 decliners, compared with two among the original
22. Averaged across seeds per stock, separated ridge beat holding on 22
of the 24 decliners, earning −0.50% versus −27.18%. Thirteen had both
positive net returns and positive short contributions. The average short
contribution was +6.59 percentage points. One-session ridge earned
−13.40% with three such successes. The models never received these
future group labels.

Across the other 61 stocks, separated ridge earned 50.96% versus 52.69%
for holding and beat 29. Its overall advantage also varied by year.
It earned 0.38% versus −5.32% in 2018, 16.45% versus 27.00% in 2019 and
16.88% versus 6.23% through December 2 in 2020. These are means of
individual account returns within each year.

## Evidence and limits

The [protocol](../../configs/experiments/stock_transfer.json) was committed
in `80cc6a9` before replay. The [one-session](../holding-horizon-2026-12-26/README.md)
and [separated](../eligible-carry-2026-12-25/README.md) annual models
reproduced every original path hash. Two replays produced byte-identical
[account statistics and monthly returns](transfer.json). Each model uses
its saved final fits. No checkpoints were selected. No Colab allocation,
new training, development scoring, retired-test access or orders occurred.
The report and chart are the only new study artifacts.

Performance on stocks excluded from these fits weighs against a simple
explanation based on memorizing the original tickers. The same dates,
market inputs, retrospective universe and repeated research leave time
overfitting and survivorship bias unresolved. All four ETFs were familiar.
A future comparison needs independently collected dates, a portfolio
fixed in advance and the same costs and holding benchmark.
