# Predicting gains and losses together

The [downside audit](../results/downside-risk-2026-12-24/README.md) found
that the model missed substantial gains during a volatile rebound. This
[fixed comparison](../configs/experiments/payoff_distribution.json) asks
whether estimating both tails of net returns helps avoid those exits.

## Model and data

For each side, a multinomial logistic model estimates the probability of
losing at least 3%, gaining at least 3%, or landing between those boundaries
over five sessions. Net returns are measured relative to cash and include
trading costs, stops, borrow and the final position mark. The two forecasts
share the same training dates. They describe separate long and short actions.

Use the original 6,422 flat-start scenarios for 22 stocks and four ETFs.
The [downside experiment](downside-risk.md) and this study share the feature
order, past-only normalization, date resampling, 2016 start and purged annual
folds for 2018–2020. The new payload retains the actual payoffs. Fit each
class's mean return and frequency using only labels released strictly before
the first decision of a fold. Compare seven daily features with 20-session
volatility alone, with identical bootstrap samples in each pair. The full
matrix covers 2 feature sets × 3 years × 3 seeds × 16 resamples × 2 sides.
No feature can set a position directly.

## Decisions and evidence

Multiply the three fitted probabilities by their training class means and
sum to estimate the advantage over cash. Compute the mean and population
standard deviation of those estimates across the 16 resamples. Request long
unless the long mean plus one standard deviation is negative. In that case
request short only when the short mean minus one standard deviation is
positive. Otherwise request cash. This margin measures variation across
training samples and has no confidence-level interpretation.

Use the same daily protective settings and 20-session holding limit as the
previous study. Repeat a request for five sessions while carrying real
account inventory forward. Include the last partial block in returns alone.
Assess pooled multiclass Brier error against training frequencies and
volatility. Require a 1% improvement over both and lower error in two of
three years against each. Returns must beat the volatility and always-long
controls and meet the [development targets](research-loop.md#development-targets)
for stocks, ETFs, median stock excess and drawdown. Require the seed mean
and two of three paired seeds to pass. No checkpoint search or retuning.
Scoring is limited to historical training folds. Keep development and
retired-test data closed.

## Execution

Prepare the immutable training payload from the [payoff study](position-payoffs.md)
with `PYTHONPATH=src .venv/bin/python -m rl_stocks.training.supervised.distribution_data`.
Use the single-use Colab CPU controller `rl_stocks.runtime.colab.distribution`
with the existing CLI interpreter via `--cli-python`. It checks kernel Python,
meters the complete session, reserves retrieval time within a one-hour job
timeout and verifies shutdown. Each exported ensemble includes coefficients,
training statistics, forecast probabilities, means and dispersion. Require
native and portable values within 1e−12 and identical position requests.

## Reproducing the completed comparison

The [report](../results/payoff-distribution-2026-12-24/README.md) includes
all seeds, the chart and the failed decision criteria. With the accepted
download and both datasets present, run the following from the project root.

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_payoff_distribution.py \
  artifacts/colab/rl-stocks-cpu-aadf2f85f53c \
  --output artifacts/payoff-distribution-v1/verified.json
```

The output must match any existing file exactly. Published JSON uses the
same values with expanded indentation. The `alternative` field compares
each non-long request with a five-session long request from an independent
copy of the same account. It includes only complete blocks. Each copy is
discarded before the next decision. This calculation is reporting-only.
