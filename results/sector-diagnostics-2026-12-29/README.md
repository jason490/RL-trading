# Does the lead depend on a single stock?

**No single stock explains the lead. One month explains most of it.**
Separated ridge with long or short requests earned the highest average
net return of five matched models. On 85 stocks absent from fitting,
its lead was 14.80 percentage points. It remained 13.64 points without
Deere and 12.13 without financials. Removing June 2020's contribution
left 2.65 points. On the original 22 stocks the lead became a deficit
of 1.51 points without June. The model remains unqualified.

[All 111 symbols](symbols.csv) · [Interactive report instructions](../../docs/sector-diagnostics.md) ·
[Complete statistics](breadth.json) · [Protocol](../../configs/experiments/sector_diagnostics.json)

![Matched sector excess with and without June 2020](sectors.png)

## Matched comparison

We verified 1,665 separate $100,000 accounts on the same 736 sessions,
January 2, 2018 to December 2, 2020. Returns include fees, adverse fill
prices and short borrowing. Average each symbol over seeds 11, 23 and 37,
then average symbols equally. These are cumulative percentages.
Drawdown is the mean maximum decline of the individual accounts.

The one-session model is the short-horizon control from the
[horizon comparison](../holding-horizon-2026-12-26/README.md).
The other four use [paired annual ridge forecasts](../eligible-carry-2026-12-25/README.md).
Daily uses seven price and volume inputs. Separated adds overnight and intraday
returns of each instrument and their averages on the original panel. L/S
requests a long or short position. The other versions can request cash.
Protections and the 20-session exit can leave any version flat.

| Model | 22 original stocks | 4 ETFs | 85 additional stocks | Additional stocks ahead | Ahead in all 3 seeds | Additional drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hold | 58.15% | 47.15% | 30.14% | — | — | −43.10% |
| One session | 45.25% | 38.07% | 29.14% | 43 | 20 | −43.06% |
| Daily + cash | 42.52% | 41.97% | 27.86% | 36 | 23 | −43.37% |
| Daily L/S | 45.63% | 40.14% | 29.02% | 34 | 20 | −45.35% |
| Separated + cash | 49.26% | 49.24% | 36.43% | 51 | 32 | −42.43% |
| **Separated L/S** | **71.24%** | **63.79%** | **44.94%** | **61** | **40** | **−45.07%** |

Separated L/S beat holding on 15/22 original stocks, 3/4 ETFs and
61/85 additional stocks on the three-seed mean. In all three seeds
the respective counts were 8, 2 and 40. The additional stocks' mean
annual excess was +2.66 points in 2018, −2.95 in 2019 and +12.92 in
partial 2020. On the original 26 instruments mean maximum drawdown was
−38.61% versus −36.05% for holding. All three seeds failed the fixed
two-point drawdown limit. See the [earlier comparison and curves](../directional-choice-2026-12-27/README.md).

## Which sectors did well?

These 85 stocks never entered the fits. The current research groupings
were applied only after simulation. Each row shows the highest net return
among the five models and matched holding. The two right columns keep
one model fixed to show how much the result depends on June. They are
differences in percentage points from holding.

| Sector | Stocks | Highest mean | Net | Holding | Separated L/S lead | Lead excluding June |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Financials | 8 | Separated + cash | 46.27% | 4.09% | +40.42 | +17.54 |
| Technology | 8 | Separated L/S | 96.20% | 77.71% | +18.49 | +7.53 |
| Energy | 8 | Separated + cash | −24.18% | −51.77% | +17.52 | −1.07 |
| Health care | 8 | Separated L/S | 57.50% | 40.29% | +17.20 | +5.82 |
| Industrials | 8 | Separated + cash | 36.93% | 15.39% | +15.30 | −1.48 |
| Materials | 8 | Separated L/S | 52.20% | 37.28% | +14.92 | +6.86 |
| Communication services | 7 | Separated L/S | 67.72% | 54.49% | +13.23 | +4.66 |
| Consumer staples | 8 | Separated L/S | 56.84% | 43.63% | +13.21 | +8.10 |
| Utilities | 8 | Separated L/S | 36.76% | 25.86% | +10.90 | +0.58 |
| Real estate | 6 | Daily L/S | 23.19% | 10.78% | −0.33 | −8.87 |
| Consumer discretionary | 8 | Hold | 71.98% | 71.98% | −2.09 | −13.17 |

Separated L/S beat holding on all eight financials, technology and health
care names by seed average. Only seven, three and five respectively beat
holding in every seed. Energy illustrates how a smaller loss can look
impressive versus a falling benchmark. Seven of eleven sectors remained
ahead after excluding June. Only two stocks represented each original
sector, so the larger group is more informative. Both samples share dates
and omit unobserved failures and delistings.

## ETFs and individual stocks

| Symbol | Highest mean | Net | Holding | Separated L/S | Seeds ahead for Separated L/S |
| --- | --- | ---: | ---: | ---: | ---: |
| SPY | Separated L/S | 74.42% | 42.41% | 74.42% | 3/3 |
| DIA | Separated L/S | 55.98% | 26.97% | 55.98% | 3/3 |
| IWM | Separated L/S | 35.91% | 22.86% | 35.91% | 2/3 |
| QQQ | Hold | 96.35% | 96.35% | 88.84% | 0/3 |
| MSFT | Separated L/S | 234.86% | 156.50% | 234.86% | 3/3 |
| CAT | Separated L/S | 92.67% | 16.85% | 92.67% | 3/3 |
| AAPL | Hold | 194.58% | 194.58% | 119.82% | 0/3 |
| DE | Separated L/S | 182.36% | 70.40% | 182.36% | 3/3 |
| MS | Separated L/S | 104.96% | 28.49% | 104.96% | 2/3 |
| NFLX | Separated L/S | 230.88% | 156.59% | 230.88% | 2/3 |
| OXY | Separated L/S | −2.59% | −68.97% | −2.59% | 3/3 |
| TJX | Hold | 73.91% | 73.91% | 40.73% | 0/3 |

These illustrate both outcomes. The [CSV](symbols.csv) includes every
stock, every model and ties. QQQ's strongest model was Daily + cash
at 92.71%. No model beat holding QQQ. An asset-by-asset winner picked
after observing these returns has no independent track record.

## Costs, shorts and missing exposure

Among additional stocks Separated L/S averaged $3,311 in costs per
account, including $303 of borrowing. It requested short exposure on
21.61 of 736 sessions and finished 21.37 sessions short, on average.
It never requested cash, yet finished 37.22 sessions flat. The holding
limit triggered 30.68 exits and stops occurred 6.00 times per account.
It changed requested direction only 7.63 times. Holding limits therefore
explain much of the time spent flat. A penalty on voluntary reversals
alone would leave most of those interruptions unchanged.

Shorts contributed 9.06 points on average. Just 8/24 declining stocks
earned both positive net returns and positive short P&L. Separated +
cash did so on 13/24, at a lower overall return. OXY had positive short
P&L and still lost money. This outcome label is for reporting only.

## Can a model tell sectors apart?

The leading ridge model has market averages and no named sector inputs.
A **separate** test covered three earlier combined SAC checkpoints
(30k, 50k and 170k steps). All 11 sector ETFs supplied 55 raw features
on 485 common training dates in 2019–2020. We swapped all 55 possible
pairs of complete sector blocks before normalization, keeping the
stock, supply/demand inputs, benchmark and flat account fixed.

| SAC seed | Mean absolute exposure change | Long/short sign changed | Exposure changed by over 10 points |
| --- | ---: | ---: | ---: |
| 11 | 34.77 pp | 20.10% | 60.68% |
| 23 | 24.24 pp | 11.89% | 34.64% |
| 37 | 41.61 pp | 21.01% | 44.10% |
| Average | 33.54 pp | 17.67% | 46.47% |

The largest average sensitivity was XLC with XLE (40.82% sign flips).
XLK with XLE yielded 22.02%. A second disjoint swap changed the first
swap's effect by 28.02 points on average. This is consistent with a
nonlinear policy, including saturation at its action bounds. The
[full probe](probe.json) shows every pair. Undoing each swap restored the input. The
double-swap prediction control exactly restored the original actions. No simulated trades used altered inputs.

Sector identity affects actions. These artificial swaps cannot show that
one sector predicts another or that a model profits from the relationship.
In the [matched 250k SAC experiment](../indicator-followup-2026-10-16/README.md)
the sector-only model fell from 30.78% at selected checkpoints to −11.30%
at final weights, versus 30.60% for holding. Keep forecasts, sector
sensitivity and realized net results distinct.

## Verification and retention

The first inspection used previously published aggregate outputs. This
retrospective diagnostic cannot serve as an independent selection gate.
Checksums on saved control paths, model files, held accounts and both replay
outputs matched. We verified all 375 focused tests and the desktop and mobile
explorer again on December 30. Cleanup removed 66 redundant staging files
(24,814,516 bytes) after comparing the 30 per-seed account and contribution
files, all summaries and the complete probe. Retained evidence includes
the path hashes, source protocols, raw archives, fitted models, chart and
individual results. This diagnostic used zero Colab units. No retired-test
outcomes, new training, broker orders or promotion.
