# Where drawdowns occurred · December 27, 2026

**March 2020 contained the worst trough for 58 of 66 original stock
accounts and 195 of 255 additional stock accounts** for separated ridge
restricted to long and short requests. All 12 ETF accounts also reached
their worst trough that month. The counts pool three seeds on shared
dates. Each stock contributes three observations.

## Separated ridge without voluntary cash

| Panel | Model drawdown | Holding on same dates | Holding own drawdown | Long | Short | Overnight | Day | Dividends | Costs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original stocks | −38.91% | −34.87% | −36.40% | −38.72 | −0.19 | −28.14 | −11.10 | +0.56 | −0.24 |
| ETFs | −36.93% | −34.03% | −34.07% | −36.93 | 0.00 | −28.63 | −8.36 | +0.21 | −0.16 |
| Additional stocks | −45.07% | −41.33% | −43.10% | −44.73 | −0.34 | −20.66 | −25.21 | +1.34 | −0.54 |

Long and short sum to model drawdown. The last four columns give a
second breakdown in points of peak equity. Each account uses its own
peak and trough. Holding uses passive equity at the same starting close
for the matched interval. The original gate compares separate maximum
drawdowns. Selecting on model losses biases matched intervals against
the model. These differences cannot establish the effect of a risk rule.

Long losses dominated. For original stocks the overnight difference
against matched holding was −3.59 points and the daytime difference
was −0.15. For the additional stocks these differences were −2.41 and
−0.62 points. Daytime losses were large on the additional panel, but
holding also lost 24.59 points during the day in those same intervals.

## Comparison and timing

Each cell shows average maximum drawdown, followed by cumulative excess
over holding through 2019 and the additional contribution in 2020
through December 2. Both excess figures use points of starting capital.

| Model | Original stocks | ETFs | Additional stocks |
| --- | ---: | ---: | ---: |
| Daily with cash | −36.13% / −8.30 / −7.32 | −38.03% / +2.16 / −7.34 | −43.37% / −2.77 / +0.48 |
| Daily long or short | −40.70% / −5.99 / −6.52 | −38.03% / +2.16 / −9.16 | −45.35% / −2.19 / +1.07 |
| Separated with cash | −35.70% / −6.02 / −2.87 | −33.29% / +3.44 / −1.35 | −42.43% / −3.51 / +9.80 |
| Separated long or short | −38.91% / +0.60 / +12.50 | −36.93% / +14.36 / +2.28 | −45.07% / +0.44 / +14.36 |

The stock advantage depended heavily on 2020. The ETF lead had already
built up by 2019. The [original failure](../directional-choice-2026-12-27/README.md)
stands. Test whether one-session downside can be predicted before using
it to adjust size. Future dates of drawdowns stay outside the inputs.

[Method](../../docs/pnl-bridge.md#drawdown-windows) committed at `34d12a0`.
[All peak and trough dates and seed summaries](diagnostic.json) cover
1,332 accounts and 980,352 sessions. All 24 policy and holding panel
pairs matched their original hashes. No training, later data, selection,
Colab charges or staging. No new trading decisions.
