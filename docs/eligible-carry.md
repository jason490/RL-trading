# Forecasting the first tradable overnight return

The [exposure audit](../results/payoff-distribution-2026-12-24/README.md#start-date-sensitivity)
found an overnight deficit across every start tested. This
[fixed comparison](../configs/experiments/eligible_carry.json) tests whether
separating past overnight and daytime moves improves forecasts and realized
results. Mandatory exits remain active. Sentiment is excluded pending source
verification.

## What can be predicted

After session t closes, the earliest new entry is the t+1 open. A trade
entered then cannot capture the gap from t close to t+1 open. Instead simulate
two actions from flat, short and long. Each faces the usual gap checks,
whole-share sizing and protective orders on t+1. Compute four targets.

- Net short and long payoffs after liquidation at the t+2 open.
- For each side, the difference between that payoff and liquidating at
  the t+1 close. Use the same initial capital for both branches. The
  difference includes overnight borrow, splits, dividends, gap protections
  and exit costs. An already closed position contributes zero.

Use the t+2 bar release to timestamp all four labels. The t+2 close, high
and low never enter the payoffs. The close liquidation is a hypothetical
reference used only to construct the label. In the real continuous replay
the policy cannot submit a same-close exit. The final execution per symbol
has no complete label and contributes only to returns.

## Inputs, fitting and decisions

Both arms use the original seven daily features and all 26 instruments.
The second appends trailing means of split- and dividend-aware overnight
returns and daytime price returns over 1, 5 and 20 sessions. Append the
same six quantities averaged across the 26 instruments after confirming
identical publication timestamps. These retrospective symbols are subject
to survivorship bias. No news or future cohort labels enter the inputs.

Start eligible training executions in 2011. For each year from 2018 to
2020, fit the normalizer and four-output ridge model on rows whose labels
were available strictly before the first decision of the year. Resample
20-session blocks of complete dates circularly within the fit period.
Use the same draws across arms, 16 fits per ensemble and seeds 11, 23 and
37. The ridge penalty is 0.25 times the sampled row count with an unpenalized
intercept. Estimate the full and incremental payoffs jointly. A control
uses the eligible training means.

Start each symbol with a long request. Switch to the highest mean full
payoff among actions that exceed the prior request by more than six basis
points plus one standard deviation of the paired bootstrap difference.
Cash has a forecast of zero. Carry the prior request across years. Actual
positions can diverge after protective or 20-session exits. Keep all
simulation defaults and request the same protective coordinates each day.
Flat-start training scenarios do not model every possible inventory state.

## Pass criteria and execution

Require at least 1% lower pooled squared error on incremental payoffs than
both the seven-feature arm and the historical mean, with improvement in
two years against each. Require lower full-payoff error than the seven-feature
arm. Net returns must exceed both that arm and always long. Apply the
[stock, ETF, median stock and drawdown requirements](research-loop.md#development-targets)
to the seed mean and at least two paired seeds. No retuning, checkpoint
search, development scoring or retired-test access.

Prepare the payload with
`PYTHONPATH=src .venv/bin/python -m rl_stocks.training.supervised.carry_data`.
The single-use CPU controller is `rl_stocks.runtime.colab.carry` with
`--cli-python` pointing to the existing CLI interpreter. Use a clean
checkout and shared ledger. Require the checked kernel, 18 restored
ensembles, agreement within 1e−12 on all four predictions and exact
requests for all previous directions. Verify shutdown before acceptance.

## Replaying the completed comparison

With the retained session archive, extracted models and original datasets,
run the following from the project root. This verifies acceptance, hashes,
model restoration and matched holding paths before recording results.
The output is immutable and an identical replay is allowed.

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_carry.py \
  artifacts/colab/rl-stocks-cpu-6788bb0648f9 \
  --output artifacts/eligible-carry-v1/verified.json
```

The [December 25 report](../results/eligible-carry-2026-12-25/README.md)
includes monthly returns, forecast errors and realized overnight and intraday
contributions. Both overnight comparisons failed in every year. The full
payoff forecasts determine requests. The incremental predictions evaluate
the hypothesis independently.

## Checking concentration

Run `PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.carry_concentration`
with the original datasets, evaluation and extracted models. The audit
checks decision ordering and all account and holding digests, then reconciles
daily fills to observed equity. It partitions paired net and intraday changes
by month, symbol and requests. A request key of `1/-1` means daily requested
long and separated requested short. Matched requests can have different
cash flows due to prior exposure. The [sensitivity report](../results/eligible-carry-2026-12-25/README.md#concentration-of-the-improvement)
explains the fixed-denominator date sums and reweighted symbol means.
Do not feed the identified dates, symbols or future outcomes into a model.

## Checking cross-stock predictions

Run `PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.carry_errors`
to reproduce the [forecast audit](../results/eligible-carry-2026-12-25/README.md#cross-stock-forecasts).
For each date and action, split prediction errors into their cross-sectional
mean and deviations from that mean. Sum their squares separately and verify
they reconcile to the original squared error. Repeat for stocks alone.
Measure daily Spearman correlation across the 22 stocks using average ranks
for ties. Report undefined dates separately. Daytime labels equal the full
payoff minus the incremental overnight payoff. No close trade is introduced.
