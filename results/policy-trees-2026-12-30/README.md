# Six models on the same stocks and ETFs · December 30, 2026

**Separated ridge with long or short requests still leads on return.**
The new policy trees reduced average maximum drawdown by 8.18 percentage
points on the 85 stocks outside training. They earned 32.40% versus 30.14%
holding. The lead disappeared without March 2020 or without real estate.
Trees also lagged holding on the original stocks and ETFs. **Zero of three
seeds passed.** The ridge leader failed its own drawdown requirement earlier.

[All 111 tickers](symbols.csv) · [All sectors](sectors.csv) ·
[Offline explorer](../../docs/sector-diagnostics.md) ·
[Protocol](../../configs/experiments/policy_trees.json) ·
[Methods](../../docs/policy-trees.md) · [All seeds and curves](evaluation.json) ·
[Tree results by group](breadth.json) · [Ridge results](../sector-diagnostics-2026-12-29/breadth.json)

## Which models did best?

Each instrument starts with $100,000. These are cumulative returns from
January 2, 2018 through December 2, 2020 after fees, impact and short
borrowing. Average seeds 11, 23 and 37 for each symbol, then average symbols
equally. The 85 stocks were excluded from fitting. All panels share the
same dates. The universe favors companies with complete histories.

| Model | Original 22 stocks | 4 ETFs | 85 other stocks | Ahead on other stocks | Ahead in every seed | Mean drawdown on other stocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 58.15% | 47.15% | 30.14% | — | — | −43.10% |
| One session | 45.25% | 38.07% | 29.14% | 43 | 20 | −43.06% |
| Daily + cash | 42.52% | 41.97% | 27.86% | 36 | 23 | −43.37% |
| Daily L/S | 45.63% | 40.14% | 29.02% | 34 | 20 | −45.35% |
| Separated + cash | 49.26% | 49.24% | 36.43% | 51 | 32 | −42.43% |
| **Separated L/S** | **71.24%** | **63.79%** | **44.94%** | **61** | **40** | −45.07% |
| Policy trees | 48.94% | 33.29% | 32.40% | 51 | 36 | **−34.92%** |

L/S means the ridge model can request long or short. Separated adds
individual and panel overnight and intraday returns. The five ridge arms
update requests daily. The policy trees learn exposure, stop, near target
and zone width jointly every 20 sessions. The model stays flat after an
early exit until the next block. All six use the same simulator.

![Monthly net return and spread across seeds](returns.png)

## Do the winners carry over to different stocks?

The same model led in **four of 11 sectors** when comparing the two original
stocks in each sector with the other six to eight stocks. The rightmost column
removes the strongest calendar month's contribution to each additional
sector winner's lead, holding later trades fixed. No model uses this ranking
to choose trades. Categories are retrospective. Both samples use the same
market events and sector leaders can change again on new dates.

| Sector | Original winner | Additional winner | Net | Hold | Ahead all seeds | Lead without best month |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Financials | Separated + cash | Separated + cash | 46.27% | 4.09% | 6/8 | +19.05 pp |
| Real estate | Policy trees | Policy trees | 54.11% | 10.78% | 5/6 | +12.38 pp |
| Technology | Separated L/S | Separated L/S | 96.20% | 77.71% | 3/8 | +7.53 pp |
| Utilities | Policy trees | Policy trees | 46.86% | 25.86% | 7/8 | −2.66 pp |
| Communication services | Separated + cash | Separated L/S | 67.72% | 54.49% | 2/7 | +4.66 pp |
| Consumer discretionary | Separated L/S | Policy trees | 75.66% | 71.98% | 2/8 | −12.71 pp |
| Consumer staples | Policy trees | Separated L/S | 56.84% | 43.63% | 3/8 | +8.10 pp |
| Energy | Separated + cash | Policy trees | −20.56% | −51.77% | 8/8 | +14.47 pp |
| Health care | Separated + cash | Separated L/S | 57.50% | 40.29% | 5/8 | +5.82 pp |
| Industrials | Separated L/S | Separated + cash | 36.93% | 15.39% | 3/8 | +2.31 pp |
| Materials | Holding | Separated L/S | 52.20% | 37.28% | 4/8 | +6.86 pp |

March 2020 was the strongest month for the tree winners. June 2020 was
strongest for the ridge winners. Energy shows why beating holding can
still mean losing money.

| Asset | Best net result | Return | Hold | Seeds ahead |
| --- | --- | ---: | ---: | ---: |
| SPY | Separated L/S | 74.42% | 42.41% | 3/3 |
| DIA | Separated L/S | 55.98% | 26.97% | 3/3 |
| IWM | Separated L/S | 35.91% | 22.86% | 2/3 |
| QQQ | Holding | 96.35% | 96.35% | — |
| MSFT | Separated L/S | 234.86% | 156.50% | 3/3 |
| DE | Separated L/S | 182.36% | 70.40% | 3/3 |
| C | Separated + cash | 63.32% | −16.52% | 3/3 |
| VTR | Policy trees | 82.23% | −7.30% | 3/3 |
| LOW | Policy trees | 112.89% | 69.65% | 3/3 |
| AAPL | Holding | 194.58% | 194.58% | — |

For the ridge leader the 14.80-point lead on additional stocks remained
13.64 points without Deere and 12.13 without financials. Removing June
left 2.65 points. For trees, removing Ventas left 1.22 points but removing
all six real estate stocks left −0.86 points. These checks cannot rule out
overfitting to familiar dates or repeated research on the same sample.

## Policy tree checks

| Group | Seed 11 | Seed 23 | Seed 37 | Unsplit roots | Daily long | Holding | Tree / hold drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original stocks | 45.20% | 46.43% | 55.21% | 49.60% | 43.85% | 58.15% | −26.33 / −36.40% |
| ETFs | 27.76% | 29.92% | 42.19% | 28.02% | 40.14% | 47.15% | −25.02 / −34.07% |
| Additional stocks | 29.66% | 32.10% | 35.46% | 30.66% | 22.50% | 30.14% | −34.92 / −43.10% |

Cash earned 0%. The root control always chose wide long exposure. The
tree's average drawdown improvement on the additional stocks relative to
that control was only 0.48 points. Most of the improvement over holding was
also present without feature splits. Pooled forecast squared error across
complete original action payoffs was 0.55% higher than the unsplit estimates.

| Tree excess in points | 2018 | 2019 | Partial 2020 | Full period | Without March 16 | Without March |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original stocks | −6.80 | −5.65 | +9.02 | −9.20 | −20.86 | −23.49 |
| ETFs | −8.92 | −7.48 | +8.69 | −13.86 | −25.84 | −30.20 |
| Additional stocks | −3.92 | −5.01 | +13.73 | +2.26 | −8.46 | −11.56 |

The first three columns use capital at each year’s start. Omissions use
paired daily P&L divided by initial capital. Every seed uses the final fit
for each year. No checkpoint selection, extended training or retuning.
The model beat holding on 11 original stocks and one ETF by seed mean.
Median stock excess was +0.45 points on original stocks and +3.45 points
on additional stocks. The mean and all three seeds failed the joint gate.

Of 9,435 additional-stock decisions, 7,557 selected long with the widest
settings, 305 chose cash and just 70 chose short. On average each account
finished 118.98 sessions flat and 1.20 short, out of 736. Short contributions
by seed were −0.55, −0.02 and +1.49 points on the additional stocks.
Of 24 decliners, 1, 0 and 5 respectively had positive net and positive
short P&L. On original stocks the corresponding contributions were −0.49,
0.00 and +0.63 points with 0/2 decliners meeting both conditions in every
seed. ETF contributions were −1.62, 0.00 and +3.28 points. Declining labels
serve reporting only.

## Verification and retention

The [registered job](../../configs/experiments/policy_trees.json) used Colab
CPU `rl-stocks-cpu-a5ac0247bd9c`, Python 3.13.18, source `33a5b0c`.
All nine model exports and native predictions verified. Evaluation
`804d3da` produced identical results twice. An independent replay checked
per-symbol outcomes, baselines and short attribution against those results.
The trained models and original archive remain in the local session folder.
[Cleanup](cleanup.json) removed the 9,387,714-byte duplicate upload only.
Shutdown verified. Measured balance change 0.00 units, estimated charge
0.002909 at 0.08 units per hour, ledger 42.399758. Balance 199.74, zero
assignments. No validation or retired test evaluation, promotion or orders.

Keep this hypothesis closed. Test whether information from other sectors
improves forecasts on later dates before using it in any new trading model.
The separate frozen observation campaign cannot confirm these trees.
