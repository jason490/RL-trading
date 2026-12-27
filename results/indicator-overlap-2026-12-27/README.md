# Can the existing forecasts complement each other?

**Skip an ensemble of these four predictors.** None met the minimum
economic requirements on the original panel. EMA/SMI and SwingTrend
also produced very similar forecasts. We did not fit an ensemble, change
requests, evaluate new trading rules or access the retired test.

## Economic prerequisites

The screen uses 22 stocks and SPY, QQQ, IWM and DIA from January 2,
2018 through December 2, 2020. It requires stock mean, ETF mean and
median stock excess of at least −2 percentage points each and no more
than two points of additional average maximum drawdown. Apply those
requirements to at least two seeds and to the three-seed mean. We
recomputed them separately for every predictor, including controls.

| Ridge inputs | Stock excess (pp) | ETF excess (pp) | Seeds meeting all four requirements |
| --- | ---: | ---: | ---: |
| Original seven | −12.90 | −9.07 | 0/3 |
| Separated overnight and intraday | −8.88 | +2.09 | 0/3 |
| EMA/SMI | −7.61 | −10.65 | 0/3 |
| SwingTrend | −8.63 | −13.35 | 0/3 |

## Forecast overlap

Each comparison uses the same one-session long-minus-short payoff target.
Correlations are Pearson correlations pooled across instruments and dates
within each seed and then averaged over seeds. Forecasts and request
counts use 19,136 decisions per seed. Error comparisons use the 18,876
common labeled observations. Requests carry their own previous state
across annual folds. Disagreement is the fraction of decisions for which
the two models requested different positions.

| Inputs compared | Forecast correlation | Error correlation | Request disagreement |
| --- | ---: | ---: | ---: |
| Original and EMA/SMI | 0.9942 | 0.999989 | 2.47% |
| Original and SwingTrend | 0.9861 | 0.999976 | 5.67% |
| EMA/SMI and SwingTrend | 0.9830 | 0.999969 | 6.42% |
| Original and separated | 0.6920 | 0.998870 | 35.86% |
| Separated and EMA/SMI | 0.6890 | 0.998867 | 36.67% |
| Separated and SwingTrend | 0.6811 | 0.998839 | 36.46% |

All models subtract the same realized payoff when computing errors.
Large shared market moves can dominate this statistic. A high error
correlation alone cannot rule out useful combinations. The separated
model made more distinct requests, but still missed the stock requirement.
The [roadmap](../../docs/model-roadmap.md) requires credible individual
models before attempting combinations or prospective confirmation.

## Reproduction

Run `python -m rl_stocks.evaluation.indicator_overlap` with the archived
Colab exports and original inputs. The [diagnostic](diagnostic.json)
binds each source evaluation by checksum. All 36 annual forecast files
were checked against their accepted hashes. The script verifies key order,
common targets and request counts. Two final runs agreed exactly. This
offline audit used no Colab units and retained only the compact report.
