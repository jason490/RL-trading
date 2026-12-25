# Peer-relative payoff regression

The [earlier comparison](../results/eligible-carry-2026-12-25/README.md#concentration-of-the-improvement)
depended on one market-wide move. The new [fixed study](../configs/experiments/peer_payoffs.json)
asks if learning differences across instruments on the same date helps
predict full net payoffs more reliably. Both models see the same seven
daily inputs and use the [original simulator and targets](eligible-carry.md).

## Controlled comparison

For each of 2018, 2019 and 2020, normalize inputs with the earlier
training observations only. Purge any training label released at or after
the first decision. Use the same 16 circular 20-session block samples per
seed and year in both arms. Seeds are 11, 23 and 37. Each sample keeps
all 26 instruments together. Neither arm receives text or future labels
at inference.

- **Absolute** fits ordinary ridge regression on standardized inputs and
  the four original targets. Its exact simulated account paths must match
  the previous daily model.
- **Peer** subtracts the contemporary group mean from each input. The
  22 stocks and four ETFs have separate means and must share release
  times. Center the four training targets the same way over complete
  dates. Restore each bootstrap sample's historical mean payoff across
  instruments in the fitted intercept. At inference, only features are
  centered. This removes time-varying shared predictions and allows a
  learned long-run baseline.

Both models decide using only the short and long full payoff forecasts.
Keep the six-basis-point margin and paired uncertainty requirement, cash
option, continuous inventory, stops, profit targets and 20-session cap.

## Decision criteria

Require lower pooled within-date squared error for full stock payoffs than
both the absolute model and the historical mean, with at least two years
better than absolute. Require higher mean daily stock rank correlation than
absolute and zero. Compare the predicted and observed long-minus-short
spread using Spearman ranks. Undefined observations cannot improve the score.

Net returns must beat both the absolute model and always long. The paired
mean net advantage over absolute must stay positive after subtracting the
largest contributing date on the original paths. For the seed mean, average
paired differences by date before finding the largest contribution.
Keep stock and ETF mean excess, median stock excess and drawdown within
two points of holding. Require the seed mean and two individual seeds
to pass. No checkpoint search, development scoring, retired-test access
or trading promotion follows this screen.

## Running the study

Use the [verified Colab setup](setup.md) and the retained carry payload.
Prepare inputs with `PYTHONPATH=src .venv/bin/python -m rl_stocks.training.supervised.peer`.
Run `rl_stocks.runtime.colab.peer` as a module from a clean checkout with
`--cli-python` set to the installed CLI interpreter. The controller checks
the default kernel and ledger, caps the CPU job at one hour including
retrieval and reserves 15 minutes for cleanup. No automatic retry.
