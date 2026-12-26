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

## Interrupted attempt and recovery

The December 25 controller disappeared after kernel inspection. The last
meter reading still showed an active CPU assignment. On December 26 the CLI
reported no server sessions and zero assignments twice. No model archive
was available and no performance metrics can be inferred. The [receipt](../results/peer-payoffs-2026-12-26/interruption.json)
records the balance change and the larger conservative charge through
verification. The actual end time is unknown. The original claim and
ledger remain intact. All 906 upload entries matched retained sources
before removal of the 16,450,687-byte duplicate.

The reviewed recovery uses a separate single-use claim and checks the
interrupted session identity, accounting and shutdown before allocation.
It keeps the original data, model protocol and gates. Before setup it arms
a daemon timer in the current managed kernel to request
[Colab runtime release](https://github.com/googlecolab/colabtools/blob/main/google/colab/runtime.py)
at the controller deadline. The timer is a fallback only. Kernel loss or a
runtime API failure can defeat it. Continue local minute metering, bounded
retrieval and explicit shutdown verification on every run.

## Reproducing the results

The [December 26 comparison](../results/peer-payoffs-2026-12-26/README.md)
failed the predictive and economic criteria. To replay from the retained
session archive, extracted ensembles and immutable input datasets, run

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_peer.py \
  artifacts/colab/rl-stocks-cpu-22b74c153248 \
  --output artifacts/peer-payoffs-v1/verified.json
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.peer_requests
```

The evaluation verifies the archive, all models, chronological decision
keys, holding paths and exact control histories. The request audit uses
the published evaluation digest. Each count key encodes previous request,
highest forecast payoff and next request. Directions −1, 0 and 1 mean
short, cash and long. A change in request differs from an actual execution.
The audit never executes an alternative strategy.

## Inventory after exits

Run `PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.peer_inventory`
to reproduce the [entry audit](../results/peer-payoffs-2026-12-26/README.md#requests-after-mandatory-exits).
This audit inspects the alternative decision only at the observed state.
The [separate replay protocol](../configs/experiments/inventory_replay.json)
fixes how to test the entire changed path using both frozen models.

The [closing inventory replay](../results/peer-payoffs-2026-12-26/README.md#closing-inventory-replay)
uses the same retained inputs. Reproduce it with
`PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.inventory_replay`.
The simulator updates inventory after each day's fills. The next decision
can use that prior close, including an earlier stop or required exit.
It cannot see the coming opening price or gap execution. The evaluator
independently replays those requests, checks baseline digests and compares
all paired differences with the preregistered criteria.

## Entry costs and switching requirements

The [entry comparison](../configs/experiments/flat_entry_replay.json)
tests a single explanation for the low exposure in the closing inventory
replay. Each simulated training payoff already pays fees and impact
on its actual fills. One basis point in fees and two in impact per
side imply approximately six basis points for a full-size round trip.
Shorts may also pay borrow. The switching rule adds a separate six-basis-point
hurdle to a paired uncertainty estimate. It does not
debit another fee from the account.

When starting from cash the target directly models a new round trip.
The comparison removes only the fixed entry hurdle in that state. It
keeps all trading charges and the uncertainty requirement. Inherited
positions have different turnover and protection histories, so the
original switching rule stays in place while invested. Keep the same
initial long prior and match every original inventory path first.
Do not search for an intermediate threshold or revise the original
predictive gates.

Run `PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.flat_entry`
with the original datasets, retrieved Colab ensembles and prior reports.
The evaluator reconstructs simulated labels and costs, checks all original
inventory digests and writes [the results](../results/peer-payoffs-2026-12-26/flat-entry.json)
once. The [entry comparison](../results/peer-payoffs-2026-12-26/README.md#entry-cost-comparison)
is closed. The changed policy improved on the inventory replay but failed
the original strategy and matched holding criteria.
