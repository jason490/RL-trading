# Five-session leave-long advantage

The [registered study](../configs/experiments/leave_long.json) asks whether
leaving an inherited long position can improve net returns over holding.
It uses the original 26 symbols, seven causal daily features, and the
unchanged open-hold-v1 execution contract. The historical data ends on
November 30, 2023. This study never fetches market data.

## Learning and execution

After close t, measure the long return L from open t+1 through open t+6,
adjusting share count for splits and adding cash dividends. Corporate actions
precede fills, so the entry day's entitlement is common to both paths and
the restoration day's entitlement belongs to the exposure being closed.
Estimate two net advantages with standardized ridge regression (alpha 1,
unpenalized intercept).

* Cash earns zero. Its advantage is −L less 6 basis points.
* A short earns −L before costs. Its advantage is −2L less 12 basis points
  and five closes of borrow at 3% per year on marked short notional, using
  252 sessions per year.

These targets assume fixed round-trip friction on initial notional. Daily
execution uses actual simulated fills, whole shares, stops, zones and costs.
Request long when neither estimate is positive. Otherwise use the larger
estimate and choose cash on a tie. Reassess daily with no extra hurdle.
Protective coordinates remain [1, 1, 1].

## Historical tests

For each annual fit in 2018–2020, require the restoration open to precede
January 1. Fit standardization on those rows alone. Freeze the development
fit through December 2, 2020. Reused January 4, 2021 through November 30,
2023 episodes are exploratory only. No 2024 or later bars are eligible.

Compare matched holding, always-long and the published one-day sign control.
Require control reproduction within 0.01 percentage points and the existing
[screen gates](../configs/experiments/leave_long.json). Stop on seed 11
failure. Seeds 23 and 37 test deterministic reproducibility only.
Keep the 1 bp fee and 2 bp impact per leg. Only after all screens pass,
replay frozen weights with zero fee and unchanged impact for reporting.

Separately measure the profitability goal in each window. For stocks and
ETFs separately require positive annualized net return, at least five
percentage points above matched holding annualized, and at most two points
of additional mean maximum drawdown. Compound equal starting capital over
252 sessions per year. Require positive median stock excess and positive
group excess after separately subtracting the best day, month and year
from cumulative excess. These checks keep the original capital paths.
Rolling twelve-month slices overlap. Report declining stocks and side
P&L only after replay. Historical results alone cannot justify promotion.

## Reproduction

Use the original frozen dataset and a clean checkout with the central
usage ledger. The [CPU runner](../configs/experiments/leave_long_runtime.json)
enforces one claim, kernel inspection, metering, artifact retrieval and
verified shutdown. The reporting command reads the published artifacts.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.runtime.colab.leave_long --cli-python "$COLAB_CLI_PYTHON"
PYTHONPATH=src .venv/bin/python -m rl_stocks.reporting.leave_long
```

## Outcome

[Seed 11 failed](../results/leave-long-2026-12-31/README.md) the stock
drawdown limit by 0.33 points. The candidate beat holding by 3.04 points
overall in the screen, but stocks trailed holding by 0.37 points. The
annualized advantage reached five points only for screening ETFs. The
exploratory window missed the profitability goal in both groups.
The linear study is closed. No confirmation repeats or fee sensitivity ran.

The published one-day control retains its original decision-date cutoff
for reproduction. Only the new candidate applies the five-session
restoration cutoff. The last eligible annual label dates were December 29,
2017, December 31, 2018 and December 31, 2019.

Run `PYTHONPATH=src .venv/bin/python scripts/verify_leave_long.py` to
replay all saved models and audit the worst tenth of five-session long
returns in the screen. The candidate requested cash or short on just
98 of 1,900 such occasions. Mean forecast cash advantage was −0.55%
against a realized +6.86%. These overlapping observations were grouped
after replay. They cannot establish that a particular model would have
anticipated the declines.

## Volatility-trend interaction screen

The registered [interaction follow-up](../configs/experiments/leave_long_interaction.json)
appends one fold-standardized product of `volatility_20` and `ema_50_ratio`
to the seven standardized inputs under the unchanged `open-hold-v1` contract
and alpha-1 penalty, keeping the frozen linear parent candidate as an extra
comparator.

```bash
PYTHONPATH=src .venv/bin/python -m rl_stocks.runtime.colab.leave_long_interaction --cli-python "$COLAB_CLI_PYTHON"
PYTHONPATH=src .venv/bin/python -m rl_stocks.reporting.leave_long_interaction
PYTHONPATH=src .venv/bin/python scripts/verify_leave_long_interaction.py
```

[Seed 11 passed](../results/leave-long-interaction-2026-12-31/README.md) all
declared 2018–2020 historical screen gates (and deterministic repeats 23 and
37 matched): overall net return was 59.49% versus 56.45% holding (+3.04 points),
stock mean drawdown improved to −38.35% versus −36.40% holding (1.95-point gap,
within the 2.00-point limit), ETF mean drawdown was −33.74% versus −34.07%
holding (+25.82 points ETF excess), median stock excess was +0.24 points, and
rising-year excess was −1.30 points in 2019 and +2.93 points in 2020. On
exploratory 2021–2023 episodes, net return improved to 31.55% versus 30.60%
holding (+0.95 points; stocks 34.08% versus 32.63%, ETFs 17.61% versus 19.47%).
The reporting-only zero-fee replay (`fee_bps = 0.0, impact_bps = 2.0`) returned
60.51% (+4.04 points) on 2018–2020 and 32.01% (+1.40 points) on 2021–2023.

The separate +5-point annualized profitability goal was met on 2018–2020 ETFs
(+6.50 points annualized) but missed on stocks (−0.28 points on 2018–2020;
+0.42 points on 2021–2023). Because $y_{\text{short}} \approx 2y_{\text{cash}} - 6\text{ bps}$,
risk-neutral linear ridge keeps $\hat{A}_{\text{short}} \approx 2\hat{A}_{\text{cash}} - 6\text{ bps}$,
confining cash to a narrow ~6-bp band (186 cash versus 506 short requests on
2018–2020) and exiting on only 94 of 1,900 worst-decile five-session drops.
No prospective confirmation on fresh unseen sessions has run, and no promotion
or broker orders follow from this historical screen.
