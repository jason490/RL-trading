# Archived fixed-rule diagnostic

This comparison used no fitted machine learning models. The original code is
retained in Git at revision `de2d847`. Current experiments use indicators only
as [model inputs](../../docs/non-rl-models.md).

**All three fixed rules failed the preregistered comparison.** Adding the 15:30
Zarattini SPY breakout reduced mean return by 0.53 percentage points. The
effect differed across groups. Stocks gained 1.95 points relative to the
unmodified filter while ETFs lost 14.17 points. Two of three annual slices
improved, but the full-period criterion failed. The comparison is closed.

The [protocol](protocol.json) fixes the
2017-12-29 decision anchor and 2018-01-02 through 2020-12-02 executions.
Returns are net total returns averaged across separate accounts on the original
22 stocks and four ETFs. Each path starts with $100,000. These are reused
training dates. Comparisons with the 2021–2023 development returns would
confound the model with the market period.

| Model | Overall | Stocks | ETFs | Median stock excess | Mean max drawdown | Positive return and short P&L on decliners |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Momentum | −6.13% | −4.20% | −16.71% | −72.48 pp | −48.45% | 1/2 |
| Gaussian regime | −21.34% | −26.90% | +9.25% | −83.30 pp | −48.06% | 0/2 |
| Gaussian with Zarattini | −21.87% | −24.95% | −4.92% | −86.59 pp | −45.09% | 0/2 |
| Holding | +56.45% | +58.15% | +47.15% | 0 pp | −36.05% | — |

The identical [constant long request](../feasible-references-2026-10-31/README.md)
benchmark returned +43.28% and cash returned 0%. Final SAC returned +57.64%
on [these same fitted dates](../recurrent-offpolicy-fit-2026-10-31/README.md),
but lagged ETF holding by 17.80 points. None of these results provides
independent confirmation. The fixed predictors have no random seeds, fitted
parameters or selected checkpoints.

## What drove the losses

| Model | Net long contribution | Net short contribution | Costs already included | Mean requested direction changes |
| --- | ---: | ---: | ---: | ---: |
| Momentum | +16.06 pp | −22.18 pp | 4.72 pp | 20.4 |
| Gaussian regime | +10.70 pp | −32.04 pp | 9.46 pp | 104.7 |
| Gaussian with Zarattini | +11.73 pp | −33.60 pp | 9.17 pp | 102.5 |

The filters requested shorts on roughly 39% of decisions. Their small positive
long contributions could not offset the short losses. Even adding all reported
costs back to the paths leaves negative mean returns. This accounting does
not predict how changing the policy would affect future positions.

The [indicator](../../docs/non-rl-models.md) had 639 usable daily readings
over 736 decision dates, with 100 upper breakouts, 90 lower breakouts and
449 neutral readings. Short sessions and missing history affect availability.
All 97 unavailable dates stayed in the comparison with no additional evidence.
The monthly Alpaca SIP snapshot contains 222,236 bars including extended hours.
96,273 regular-session bars were present, with nine missing. See the
[coverage and full results](summary.json). The five-minute data determine
context only. The original Yahoo daily simulation and matched holding paths
remain unchanged. No inference about the paper's intraday trading performance
or the effect on a learned policy follows.

## Audit and cleanup

The comparison was committed as `089a555` before replay. An independent endpoint
check found four price ties where accumulated floating-point error requested a
trade. The original momentum result was −6.11%. Commit `de2d847` uses exact
endpoint comparisons. The corrected replay reproduced both Gaussian arms and
all 22 unaffected momentum files byte for byte. All 78 corrected paths and
57,408 decisions passed saved metric, holding path, fee and side reconciliation.
We checked all momentum requests against the split-adjusted endpoints.

All 85 remaining files from `artifacts/zarattini-v1/` and
`artifacts/zarattini-v2/` are preserved under their original paths inside
`artifacts/archive/zarattini-rules-2026-12-22.tar.gz`. We checked each file
byte for byte before removing loose copies. See the
[archive checksum](../direction-classifiers-2026-12-22/cleanup.json). The
[verification record](verification.json) identifies the duplicate removal
and protected ledger. No training, fitting, order submission, Colab allocation,
development scoring or retired-test evaluation occurred.

The [supervised follow-up](../direction-classifiers-2026-12-22/README.md)
tested the indicator as a model input only. The archived rule implementations
and their launcher have been removed from the active project.
