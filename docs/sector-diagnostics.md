# Comparing sectors and individual instruments

Use the [six-model comparison](../results/policy-trees-2026-12-30/README.md)
to check where a model earned its lead. The [ticker table](../results/policy-trees-2026-12-30/symbols.csv)
includes holding and sensitivity to each model's best month. The
[sector table](../results/policy-trees-2026-12-30/sectors.csv) compares
the two original stocks per sector to the additional stocks separately.
The [earlier ridge-only report](../results/sector-diagnostics-2026-12-29/README.md)
remains available.

## Explore the saved results

From the repository root with the [research environment](setup.md) installed,
generate the offline explorer. This needs only the committed aggregate results.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.reporting.policy_comparison
```

Open `artifacts/public/policy-trees-2026-12-30/explorer.html`.
The file includes its own data and controls. It makes no network requests.

1. Choose original stocks, additional stocks or broad ETFs. Extra stocks
   never entered the fits. All three groups share market dates.
2. Choose a model and optional sector. The totals apply to this group.
   The green cell in each row shows the highest return, including holding.
   The two rightmost columns always refer to the focus model.
3. Sort by the lead over holding, by the lead excluding the strongest month
   or by the lead excluding June 2020 for all models.
   A ticker search affects the table only. Select a ticker for results
   by seed, annual comparisons, maximum drawdown, short contribution and costs.
4. Compare the number of symbols ahead on the three-seed mean with the number
   ahead in every seed. Inspect drawdown and actual net profit as well. A
   positive relative return can accompany a large loss.

## What the numbers mean

The [policy trees](policy-trees.md) use the separated inputs and choose
direction and protection every twenty sessions. The other five models
can request changes every day. The two input sets for paired ridge models are daily indicators alone
and the same indicators plus separate overnight and intraday market and
individual returns. Each has a variant that can request cash and a version
that always requests either long or short. A fifth ridge control comes from
the one-session horizon study. There is one final fit per annual fold and seed.
All runs use the same next-open simulator, restrictions and execution costs.
The exposure and protective controls of those existing simulations are unchanged.

Each symbol starts with $100,000. Average the three net total returns per
symbol and weight the symbols equally. The drawdown statistic averages each
individual account's maximum decline. Medians in this report are across
symbols after averaging seeds. The original decision gate used the average
of within-seed medians. Neither statistic changes that gate.

The leave-one-out calculation removes each instrument or sector from the
reported mean and reweights the rest equally. It does not refit the model
or remove those symbols from historical market inputs. For the time checks,
subtract the chosen date or month's change in the equity difference, scaled
by initial capital. Later fills remain unchanged. Annual returns instead use
the account equity entering each year. The last year ends December 2, 2020.

Sector labels come from the [October 2026 research universe](../configs/universes/stock_research_107_complete.json).
These categories are for reporting alone. They cannot establish point-in-time
industry membership, replace missing delisting returns, or justify trading
a different model on each historical winner. New dates and previously
unseen ETFs still matter.

## Does the policy use sector identity?

The [combined SAC check](../results/sector-diagnostics-2026-12-29/README.md#can-a-model-tell-sectors-apart)
addresses a different question. Each saved model saw 55 simultaneous sector
measurements, with no issuer-sector labels. Exchange two complete five-field
blocks in raw units before applying the original normalization. Each exchange
preserves the distribution of available sector returns and their ranks
on that date. All stock, zone and benchmark inputs and the flat portfolio
state stay fixed. Score all pairs on every eligible training row, without
choosing a model or trading a modified signal.

For a second exchange, choose the next two sector indices after the second
member of the first pair, wrapping around and skipping its partner. Compare
the effect of the first swap with and without the second. A nonzero difference
indicates a non-additive response, which could also arise from the policy's
bounded output. Swaps can produce unrealistic combinations of a stock and
its peers. This check cannot establish predictive lead-lag effects. To test
those, freeze input release times and a matched control, train on earlier
observations and score later forecasts and simulated returns.

## Reproduce the audits

The replay additionally requires verified local data and frozen Colab exports
from the [horizon](../results/holding-horizon-2026-12-26/README.md) and
[separated](../results/eligible-carry-2026-12-25/README.md) studies. The probe
uses the original combined dataset and the prepared [shadow recipe](shadow-inference.md#freeze-the-campaign).
These commands perform no training.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORK=$(mktemp -d .runtime/sector-check.XXXXXXXX)
.venv/bin/python -m rl_stocks.evaluation.sector_diagnostics "$WORK/paths"
.venv/bin/python -m rl_stocks.evaluation.sector_breadth "$WORK/paths" --output "$WORK/breadth.json"
.venv/bin/python -m rl_stocks.evaluation.sector_probe .runtime/forward-shadow-config.json --output "$WORK/probe.json"
cmp "$WORK/breadth.json" results/sector-diagnostics-2026-12-29/breadth.json
cmp "$WORK/probe.json" results/sector-diagnostics-2026-12-29/probe.json
.venv/bin/python -m pytest -q tests/test_sector_diagnostics.py
```

Use the exact study revision to reproduce the source fingerprints. Per-arm
and per-seed daily contribution arrays are temporary. Keep the validated
results, underlying archives, protocols and path checksums. Inspect any
difference before clearing the new working directory.
