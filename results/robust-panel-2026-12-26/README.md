# Robust regression on the daily panel · December 26, 2026

**Close the Huber study. No seed passed.** Huber reduced pooled
forecast error by 0.061% relative to ridge, yet traded exactly like
the always-long control. Its mean net return trailed ridge by 5.09
percentage points and holding by 13.17 points. The [protocol](../../configs/experiments/robust_panel.json)
was fixed before fitting.

![Cumulative returns and paired seed differences](returns.png)

## Historical account results

The period runs from January 2, 2018 through December 2, 2020. Each
of 22 stocks and four broad ETFs started with $100,000. Returns include
execution costs, corporate actions and borrow. The drawdown column
averages individual account maximum drawdowns. The median is stock
excess return in percentage points.

| Model | Net | Stocks | ETFs | Median | Drawdown | Mean costs | Stocks ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 56.45% | 58.15% | 47.15% | 0.00 | −36.05% | — | — |
| Always long | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Ridge 11 | 50.44% | 50.52% | 49.97% | −6.93 | −40.45% | $2,818 | 6/22 |
| Ridge 23 | 51.38% | 51.45% | 51.04% | −5.17 | −40.45% | $2,781 | 9/22 |
| Ridge 37 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Ridge mean | 48.37% | 48.61% | 47.05% | −7.80 | −40.46% | $2,791 | — |
| Huber 11 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Huber 23 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |
| Huber 37 | 43.28% | 43.85% | 40.14% | −11.29 | −40.48% | $2,774 | 4/22 |

Huber ranked long first on 734, 734 and 736 of 736 dates. The few
cash forecasts never cleared the switching margin. All three seeds
requested long every day, so the Huber and always-long curves coincide.
The simulator still imposed stops and mandatory exits. Neither model
shorted or produced both positive net returns and positive short P&L
on either declining stock. Future declines were used only in reporting.

## Sensitivity to a single market event

The target is the difference between long and short simulated ten-session
payoffs. Each cell reports the reduction in squared error. Negative values
mean Huber did worse. For each reference and seed, find the session whose
overlapping labels account for the greatest absolute savings in squared
error and remove all those labels. Each comparison independently identified
April 6, 2020. All failed the required positive savings after removal.

| Seed | vs past mean | vs ridge | vs mean excluding overlapping windows | vs ridge excluding overlapping windows |
| --- | ---: | ---: | ---: | ---: |
| 11 | +3.143% | +0.184% | −2.530% | −0.910% |
| 23 | +3.558% | −0.034% | −2.557% | −1.168% |
| 37 | +4.018% | +0.032% | −2.540% | −1.243% |
| Seed mean | +3.573% | +0.061% | −2.542% | −1.107% |

Relative to ridge, Huber increased error by 4.552% in 2018 and lowered
it by 7.602% in 2019 and 0.368% in 2020. The improvement in two years
did not satisfy the stability or return requirements. Removing Huber's
strongest paired trading date left it 6.54 points behind ridge.

## Verification and next study

The [evaluation](evaluation.json) contains the full data and model
identities, annual losses, monthly returns and gates. Colab CPU session
`rl-stocks-cpu-79be48ba5ff2` used Python 3.13.18 and revision `691f18f`.
All 18 final fits restored. Nine ridge exports matched the prior study
byte for byte, and the three original ridge trading paths reproduced.
All 288 fitted Huber gradients passed the tolerance. Two independent
replays of the same exports produced identical reports. No checkpoint
selection, development evaluation, retired-test access or promotion occurred.

The meter showed a 0.00-unit debit at display precision. Estimated usage
was 0.004043 units, bringing the ledger to 42.354810. Shutdown was
verified with 199.75 units and zero assignments. The [cleanup receipt](cleanup.json)
records 8,850,832 bytes of redundant upload and progress data removed.
The archive, accepted models, immutable inputs and ledger remain local.

Proceed to the separate [daily EMA/SMI comparison](../../docs/model-roadmap.md#2-emasmi).
Use the original stock-level one-session model, since the shared panel
study did not provide evidence to carry its changes forward.
