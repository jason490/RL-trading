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

## One-session loss forecasts

The [drawdown audit](../results/drawdown-windows-2026-12-27/README.md)
identified a shared trough month on both stock panels. The separate
[session risk study](../configs/experiments/session_risk.json) asks whether
the model can anticipate losses on the next complete executable trade.
Each outcome starts flat at the next open and exits by the following
open. A net loss of at least 2% counts as an event, including actual
protection, borrowing, impact, fees and corporate actions in the original
[payoff simulation](eligible-carry.md). Score short and long separately.
Omit the final entry without a complete outcome.

Use annual 2018, 2019 and 2020 folds of the original 26 instruments.
The seven daily inputs plus 12 own and market return fields compete
against a volatility-only model and each side's eligible past frequency.
Only outcomes released strictly before the first forecast of each year
enter preprocessing and fitting. Draw 16 circular 20-date block samples
per seed, shared by models and sides. Fit unweighted logistic regression
with C of 0.01 for each side on Colab CPU. Use only the final fits.

Average squared probability error across individual examples and sides.
Require at least 1% lower pooled error versus each reference, improvement
in at least two years and lower errors separately for each side. For
each comparison require positive pooled gains after excluding both the
entries and exits touching any one session. Independently remove every
outcome touching March 2020. Count each excluded outcome once.
Apply the checks to the average losses across seeds and at least two of
seeds 11, 23 and 37. Preserve failures. A passing forecast only permits
designing a subsequent sizing study. This job has no trading actions,
checkpoint selection, later evaluation or account returns.

Run the following once from a clean committed checkout with the retained
carry dataset, verified Colab CLI and shared ledger. The job checks the
kernel before setup and enforces a one-hour timeout and 0.25-unit limit.
Replace the shell variables with the installed CLI interpreter, owned
session name and intended immutable result path.

```bash
export PYTHONPATH=src
.venv/bin/python -m rl_stocks.training.supervised.session_risk_data
.venv/bin/python -m rl_stocks.runtime.colab.session_risk --cli-python "$CLI_PYTHON"
.venv/bin/python -m rl_stocks.evaluation.session_risk "artifacts/colab/$SESSION" --output "$RESULT"
.venv/bin/python -m rl_stocks.runtime.colab.supervised_cleanup "$RESULT" --remove
```

### Inspecting probability calibration

Run `PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.risk_calibration`
with the archived session-risk models and immutable payload. The
[diagnostic](../results/session-risk-2026-12-27/calibration.json)
counts each prediction with its seed, side and observed label. Groups
include their lower boundary and the top group includes 100%. The
March group includes trades entering or exiting during March 2020.
The complement excludes all such outcomes. These checks never adjust
the probabilities used for scoring.

## Shallow tree probability study

The [calibration audit](../results/session-risk-2026-12-27/README.md#calibration-audit--december-28-2026)
found severe overconfidence in the highest predicted risk band, including
outside March. A tree assigns a new example the observed loss frequency
in its leaf. That provides a way to test nonlinear risk estimates without
extrapolating a linear relationship between each input and log odds.

Use the [fixed comparison](../configs/experiments/session_trees.json).
Keep exactly the 64,896 label pairs, annual release cutoffs, 19 fields,
volatility-only arm, preprocessing, resamples and seeds from the one-session
logistic study. Each side uses 16 trees, maximum depth four and at least
500 sampled observations per leaf. Average the leaf probabilities without
adjustment. Verify prediction parity from the exported arrays. Compare the
full trees to the matched volatility-only trees, eligible historical
frequencies and the frozen full logistic forecasts. Apply all original
probability checks against all three references jointly. No selection or
sizing on this evidence. Failure closes this hypothesis.

Use the existing session risk dataset and the same operating checks as above.
The job identifies its worker by both protocol and payload, verifies the
actual kernel, and caps the CPU allocation at one hour and 0.25 units.

```bash
export PYTHONPATH=src
.venv/bin/python -m rl_stocks.runtime.colab.session_trees --cli-python "$CLI_PYTHON"
.venv/bin/python -m rl_stocks.evaluation.session_trees "artifacts/colab/$SESSION" --output "$RESULT"
.venv/bin/python -m rl_stocks.runtime.colab.supervised_cleanup "$RESULT" --remove
```

Compare calibration on the frozen probability trees using
`PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.risk_calibration --trees`.
It checks the same bins, labels and dates as the logistic study. Run
without the flag to reproduce the original logistic report.

## Shared stock losses

On the same 735 execution dates, use all 22 original stocks and exclude
ETFs from both the peer count and the recent stock rate. For each side
measure how often a distinct stock also loses at least 2% given a loss
on the first stock on that date. Count all ordered pairs equally. This
is an ex-post description of common shocks.

For the forecast check take the mean over the last 20 complete panels
whose outcomes were released strictly before the decision. This matches
the original block length. Compare with the eligible annual frequency and
both frozen tree forecasts, retaining every year, seed, March and its
complement. Split Brier error into squared date-average residual and
within-date residual variance. Compare the same legs separately. These
diagnostics cannot change sizing or qualify a failed model. Do not search
for another window.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.shared_risk
```

## Risk on inherited positions

Check whether the original 2% loss indicator is representative of
continuous account losses. Reproduce both long-or-short policies, three
seeds, 22 stocks and four ETFs on the original training window. Select
the risk forecast for the requested side at each decision, including
requests later rejected at execution. Use the matching seed's archived
probabilities. The policy cannot observe these forecasts.

Compare three labels over the same next-open to following-open horizon.

* **Flat entry** starts a separate $100,000 account from cash and
  liquidates at the second open. This is the original training label.
* **Inherited with liquidation** starts at the first opening equity
  after corporate actions and before any opening fill. Use actual
  inventory, protections, costs, partial exits and borrow. At the second
  open process corporate actions, gap protection and liquidation on a
  private copy of the account.
* **Continuous mark** uses the same initial equity and ends at second
  opening equity after corporate actions but before fills. All opening
  executions belong to the window beginning at that open.

Reconcile marked dollar changes plus the final partial session to
terminal equity. Check all actual fills and published holding and policy
hashes. Report both kinds of label disagreement, the error of the same
probabilities on each target, each seed and both stock and ETF groups.
Split by previous close relative to requested side, long or short request
and March overlap. The comparison is descriptive, with no training,
trading change or eligibility decision. Run on the archived artifacts.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.evaluation.inherited_risk
```

## Cross-stock breadth

The [shared-risk audit](../results/session-trees-2026-12-28/README.md#shared-stock-losses--december-28-2026)
showed concurrent stock losses. The [inherited position check](../results/session-trees-2026-12-28/README.md#inherited-position-audit--december-28-2026)
found the March forecast gap persisted on actual account marks. Test
whether prices from the latest complete session improve risk predictions
beyond individual volatility. The [fixed study](../configs/experiments/breadth_risk.json)
uses 20-session volatility plus four same-time inputs.

* Equal-weight mean of the latest daily log returns of all 22 stocks.
* Population standard deviation of the same 22 returns.
* Fraction of the 22 returns strictly below zero.
* Equal-weight mean of the stocks' 20-session volatilities.

Exclude ETFs from these four aggregates. Every instrument must have its
completed features available at the same decision timestamp. Keep the
full 26-symbol evaluation panel, annual dates, historical rates, paired
block resamples, execution labels and tree settings unchanged. Compare
to the 18 immutable volatility-only and separated tree exports. Require
all probability gates against both models and the historical rate.
A single comparison with no grid search produces nine new exports.
No action, sizing change or policy promotion follows from a forecast.
The original retrospective panel has survivorship risk. Require
independent evidence before considering deployment.

Use the same dataset, ledger, verified CLI and kernel checks as the
previous study. Check Colab usage before the one-hour, 0.25-unit CPU job.

```bash
export PYTHONPATH=src
.venv/bin/python -m rl_stocks.runtime.colab.breadth --cli-python "$CLI_PYTHON"
.venv/bin/python -m rl_stocks.evaluation.breadth_risk "artifacts/colab/$SESSION" --output "$RESULT"
.venv/bin/python -m rl_stocks.runtime.colab.supervised_cleanup "$RESULT" --remove
```

## Lagged implied volatility

The [shared forecast errors](../results/payoff-trees-2026-12-28/README.md#what-drove-the-extra-error)
and [concurrent losses](../results/session-trees-2026-12-28/README.md#shared-stock-losses--december-28-2026)
motivate a separate question about the probability of losing at least
2% from the next open to the following open. The earlier
[recurrent PPO comparison](../results/vix-context-2026-10-25/README.md)
tested direct policy performance and remains closed.

The [registered probability study](../configs/experiments/vix_risk.json)
adds the previous session's log VIX close and its log change from 20
sessions earlier to each instrument's 20-session realized volatility.
Use the [audited Yahoo snapshot](../results/vix-source-2026-10-25/README.md)
only through the last training decision. Require the exact prior and
21st-prior XNYS observations. Assume availability at the current XNYS
close plus 15 minutes. Never fill a missing session. The source retains
current historical values. Original publication times and revisions
remain unverified.

Freeze all 64,896 short and long label pairs, 2,496 decision times,
fold-local scaling, label purge, block samples, annual seeds and
shallow-tree parameters. The comparison scores the original 22 stocks
and four ETFs over 735 dates per seed. Require at least 1% lower
Brier error against **each** of eligible training frequencies, the
volatility-only trees and the separated price trees. Also require both
sides to improve, lower error in at least two years, positive improvement
after removing any single date and after removing March 2020, counting
both endpoints. The mean and at least two of three seeds must pass
jointly. No tuning, selection, sizing or orders.

Build the immutable payload locally. Send only the derived training
rows alongside code and configuration to a metered CPU job. Use the
existing one-hour timeout, 0.25-unit job limit, 900-second retrieval
reserve and verified Python and shutdown checks. Use a new dated report
path. Review the staging audit before adding `--remove`.

```bash
export PYTHONPATH=src
.venv/bin/python -m rl_stocks.training.supervised.vix_risk_data
.venv/bin/python -m rl_stocks.runtime.colab.vix_risk --cli-python "$CLI_PYTHON"
.venv/bin/python -m rl_stocks.evaluation.vix_risk "artifacts/colab/$SESSION" --output "$RESULT"
.venv/bin/python -m rl_stocks.runtime.colab.supervised_cleanup "$RESULT"
```
