# Position-aware payoff regression

The [direction classifiers](../results/direction-classifiers-2026-12-22/README.md)
never requested cash. Their targets omitted the magnitude of each outcome and
assumed a fresh account each day. This [fixed comparison](../configs/experiments/position_payoffs.json)
asks whether a model can predict the extra net return from requesting short or
long exposure instead of moving to cash, given the current account.

## Examples and timing

The original 22 stocks and four ETFs supply seven daily features. Add the
actual side held, signed exposure, holding age, three protective prices relative
to the close, and whether the near target has filled. Indicators never choose
an action. Only the original training split is used. Nothing from development
or the retired test enters the payload.

Every five sessions, construct three scenarios by replaying the preceding
five sessions from a flat $100,000 account with a constant short, cash or
long request. A stop or rejection can make the actual state differ from the
request. From a copy of that state, replay each of the three possible requests
for the next five sessions, with the same stops, partial exits, reversals,
borrow and fill costs as the [simulator](simulation.md). Mark residual
inventory to the fifth close. For each risky action, subtract the equity
obtained by requesting cash and divide by initial marked equity for that
block. Cash is a zero relative payoff, even when exiting a position costs money.

The first decision for the 2018 replay is December 29, 2017. Each annual fit
uses only labels published strictly before the first decision of its fold.
A block belongs to the year of its first execution, even when it ends in the
next calendar year. Fit preprocessing on the same eligible rows. Timestamps
equal to the first decision are excluded. The 19,266 rows include correlated
scenarios and symbols. They are not independent observations.

## Training and replay

The Colab CPU worker fits one multi-output random forest per year and seed
(11, 23, 37). Each fit uses 64 trees, maximum depth five and at least 128
examples per leaf. No tuning or checkpoint search is permitted. The control
is the mean training payoff per incoming position sign. The separate holding
benchmark uses the original matched path for each symbol.

At inference, start flat and carry the actual account across decisions and
annual refits. The highest positive estimated advantage selects a side.
Ties and nonpositive estimates choose cash. Repeat that exposure request
with fixed protective coordinates for the next five sessions. Protective
fills, exchange gaps and the 20-session holding limit still apply. The final
partial block counts toward trading returns only. Training scenarios cover
histories up to five sessions old. Older live simulation states can therefore
differ from the training distribution.

## Acceptance

Require at least 1% lower pooled squared error than the position mean and
improvement in two of three years. Also require higher return than the control,
stock and ETF mean excess and median stock excess of at least −2 percentage
points versus holding, and at most two points of extra mean maximum drawdown.
Both the seed mean and at least two individual seeds must pass every criterion.
Short-side outcomes on declining stocks are reporting only. A pass permits
a separate development proposal. It cannot establish prospective performance.

## Reproduction

Use the original checksummed dataset, Python matched to the Colab kernel and
the repository lock. Prepare the immutable training payload locally with
`PYTHONPATH=src .venv/bin/python -m rl_stocks.training.supervised.payoff_data`.
The controller `python -m rl_stocks.runtime.colab.payoffs --cli-python PATH`
uses the installed CLI interpreter, a clean source revision and the shared
ledger. It claims the study once and verifies the downloaded predictions
after owned shutdown. Preserve that claim and the original run artifacts.

See the [completed comparison](../results/position-payoffs-2026-12-24/README.md) for results and limitations.

## Offline evaluation

Run the following with the accepted session folder and original datasets.
The evaluator rechecks model hashes, seed identities, normalization, native
prediction parity and the original holding paths. It never fits a model.

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_position_payoffs.py \
  artifacts/colab/rl-stocks-cpu-8d6527a5bb21 --output artifacts/position-payoffs-v1/verified.json
```

The output stores each account group's return, median stock excess, drawdown,
long and short contributions, turnover, costs and monthly cumulative returns.
The annual forecast error includes both payoff columns for every completed
scenario. A separate diagnostic measures the chosen action against moving to
cash from a copy of the actual trading account. It reports older positions
separately because their ages exceed the constructed five-session histories.
These outcomes never enter the features, decision rule or acceptance criteria.
