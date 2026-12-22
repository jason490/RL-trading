# Latest research statistics

Reviewed 2026-12-22. **No model has passed multi-seed and prospective confirmation.**
The last Colab attempt stopped. The shared ledger records a budget stop and all
owned sessions as stopped. Do not restart automatically.

## Archived fixed-rule diagnostic · 2026-12-22

On the [2018–2020 training window](zarattini-2026-12-22/README.md), momentum
returned −6.13%, the Gaussian regime model −21.34% and the same model with
Zarattini context −21.87%, against +56.45% holding. All failed. The indicator
reduced the overall mean by 0.53 percentage points. No weights were fitted,
no development or retired data scored and no Colab units spent. The dated
[results](zarattini-2026-12-22/summary.json) include annual, stock, ETF, risk
and short-side diagnostics. This comparison tested a daily adaptation of an
intraday signal. It does not establish an effect on the RL models.

## Last completed RL development comparison · 2026-10-31

Seed 11, reused 2021–2023 development history. Each return is the mean net total
return after modeled costs across 22 stock and four ETF simulations, each run
separately. Drawdown is the mean of each simulation's maximum drawdown. Stock
excess is the median difference from holding in percentage points. The last
column counts declining stocks with both positive policy return and positive
short P&L, for reporting only.

| Model | Checkpoint | Steps | Overall | Stocks | ETFs | Stock excess | Drawdown | Profitable shorts on decliners |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Buy and hold | Matched | — | 30.60% | 32.63% | 19.47% | 0.00 | −32.11% | — |
| SAC | Selected | 10,000 | 32.31% | 35.44% | 15.13% | +1.80 | −32.54% | 0/3 |
| SAC | Final | 100,000 | 30.01% | 32.70% | 15.25% | −2.70 | −33.87% | 1/3 |
| GRU-SAC | Selected | 10,000 | 31.28% | 34.28% | 14.81% | −2.30 | −32.60% | 0/3 |
| GRU-SAC | Final | 100,000 | 12.92% | 13.93% | 7.33% | −16.91 | −33.23% | 0/3 |
| Recurrent PPO | Selected | 40,000 | 21.81% | 23.08% | 14.81% | −8.99 | −34.59% | 1/3 |
| Recurrent PPO | Final | 100,000 | 18.48% | 21.77% | 0.43% | −5.24 | −35.10% | 0/3 |

The [GRU-SAC screen](recurrent-offpolicy-2026-10-31/README.md) failed and closed
before seeds 23 and 37. SAC's early lead over holding disappeared by 100,000
steps. Repeated selection on this period can exaggerate performance. One seed
cannot establish stability. The [saved comparison](recurrent-offpolicy-2026-10-31/acceptance.json)
contains the dataset and protocol hashes, all checkpoint curves and group metrics.

## Last Colab attempt · 2026-11-08

[PPO/TRPO inference](trpo-smoke-2026-11-08/remote-partial.json) produced
90 of 104 matching episode files in the last snapshot. The complete local check
passed. Remote verification remains incomplete and produced no new trading score.
Shutdown was verified. Measured usage was 0.14 units and the conservative charge
was 0.157274. Cumulative usage was 40.384180 of 150 units, leaving 109.615820
before the ceiling. Teardown starts by 130 units. The account floor remains 150
with teardown by 170. The remaining balance in the project budget does not
override the recorded stop.

## Cleanup and next action

The [December 7 cleanup](local-cache-cleanup-2026-12-07/README.md) removed
caches, staging and derived outputs. On December 22 one duplicate download
was removed (8,917,389 bytes) and its retained copy reverified. The non-RL
audit also removed 74 byte-identical paths (65,979,847 bytes). Review the
stop and the remaining study allowance before considering any further allocation.
Keep the retired test closed. Follow the [research goal](../docs/research-loop.md#research-goal)
for the next study.
