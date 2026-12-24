# Forecasting downside risk

The [payoff regression](../results/position-payoffs-2026-12-24/README.md)
overestimated short returns. This [separate experiment](../configs/experiments/downside_risk.json)
predicts the probability of a loss of at least 3% over five sessions.
It estimates long and short risk separately. Both events can be unlikely.
The probabilities do not need to sum to one.

## Inputs and timing

Reuse the 6,422 flat-account scenarios in the original training-only payoff
payload. Each example covers one of 26 symbols and one of 247 nonoverlapping
blocks. Labels include costs, stops, borrow and marked residual positions.
The seven daily features compete with a matched model trained on 20-session
volatility alone. Historical loss frequencies provide another forecast
benchmark. Only fitted model outputs can change exposure.

Use annual expanding folds for 2018, 2019 and 2020 with eligible history
beginning in 2016. Each fold discards labels published at or after the first
decision of that year. Fit preprocessing on the same earlier rows. The paired
models use the same dates and symbols. Bootstrap whole dates, keeping all
symbols together. Each arm averages 16 regularized logistic regressions per
side per seed (11, 23, 37). The shared resamples measure training variation.
The three seeds do not represent independent market histories.

## Execution and decision criteria

A long loss probability below 25% requests long exposure. At or above 25%,
a short loss probability below 10% requests a short. Otherwise request cash.
These asymmetric thresholds were fixed before fitting because short losses
were a recurrent weakness. Every five sessions recompute the probabilities
from published features. Repeat the chosen request at each next open with
the same protective coordinates and 20-session limit as the prior study.
The simulated account carries its actual inventory, while the forecast target
starts flat. The last one-session block affects returns but lacks a complete
forecast label. Ignore it only for prediction quality.

Require at least a 1% reduction in pooled squared probability error over both
the volatility model and training rates, with improvement in two years against
each. The daily model must beat both the paired volatility model and constant
long request on net return. Mean stock, mean ETF and median stock excess must
each reach −2 percentage points versus holding. Extra mean drawdown must be
at most two points. Require the seed average and two individual seeds to pass
all criteria. No threshold tuning, checkpoint search or development scoring.

## Reproduction

Prepare the immutable payload from the previous study with
`PYTHONPATH=src .venv/bin/python -m rl_stocks.training.supervised.downside_data`.
The one-use Colab CPU controller is `rl_stocks.runtime.colab.downside`. It uses
the existing CLI interpreter passed with `--cli-python`, an isolated clean
checkout, a kernel check, a one-hour job timeout and the shared usage ledger.
The worker exports numeric coefficients, intercepts, preprocessing and native
predictions after each ensemble. Accept only after verified shutdown,
restoration of all 18 ensembles and agreement on every decision.

## Completed study and replay

[Results and monthly chart](../results/downside-risk-2026-12-24/README.md)
show why this study closed. Restore the retained session directory and both
immutable datasets identified in the evaluation before running the offline
check from the project root. No Colab allocation or fitting is needed.

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_downside.py \
  artifacts/colab/rl-stocks-cpu-0bc1478c567a \
  --output artifacts/downside-risk-v1/verified.json
```

The command checks the downloaded archive, accepted model files, prediction
parity, fold identities and matched buy-and-hold paths. An existing output
must match byte for byte. The published evaluation uses expanded JSON
formatting and contains the same values.

To verify what happened when the model declined a long position, compare
the saved audit with fresh branches of each simulated account. This
diagnostic needs only the original saved fits, payload and daily dataset.

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
import json
from pathlib import Path
from rl_stocks.evaluation.downside_audit import diagnose

study = Path("results/downside-risk-2026-12-24")
session = Path("artifacts/colab/rl-stocks-cpu-0bc1478c567a")
assert diagnose(study, session) == json.loads((study / "long-alternative.json").read_bytes())
PY
```

A positive long advantage means requesting long for five sessions would
have left more equity than the original request. Counts cover complete
blocks only. These values are diagnostic and never enter model selection.
