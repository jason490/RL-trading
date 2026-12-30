# Frozen models on 22 additional November stocks · December 30, 2026

**Holding returned 66.84% on the 20 full-history names.**
All six frozen models trailed that matched holding path. Policy trees
came closest at 65.08% with mean
drawdown -35.82% versus
-45.09% for holding.
The two shorter listings, DOW and FOX, are reported separately.
This is a frozen diagnostic. No fitting, threshold change, model
reselection or promotion followed.

[Every ticker](symbols.csv) · [Protocol](../../configs/experiments/expanded_transfer.json) ·
[Replay](replay.json) · [Methods](../../docs/expanded-transfer.md)

## Full-history names

Each account starts with $100,000. Results cover January 2, 2018
through December 2, 2020 after costs. Seeds 11, 23 and 37 are averaged
per symbol, then symbols are averaged equally. These 20 stocks listed
early enough for the same policy-tree anchors as the original panel.

| Model | Net | Holding | Drawdown | vs hold DD | Short | Ahead | Ahead all seeds | Without best month |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Holding | 66.84% | 66.84% | -45.09% | — | — | — | — | — |
| One session | 34.70% | 66.84% | -45.50% | -0.41 pp | -3.05 pp | 11/20 | 4/20 | -37.52 pp |
| Daily + cash | 34.02% | 66.84% | -45.38% | -0.29 pp | -3.14 pp | 10/20 | 6/20 | -39.60 pp |
| Daily L/S | 35.08% | 66.84% | -47.98% | -2.89 pp | -5.14 pp | 8/20 | 5/20 | -38.03 pp |
| Separated + cash | 52.41% | 66.84% | -43.56% | +1.53 pp | -0.88 pp | 10/20 | 8/20 | -29.12 pp |
| Separated L/S | 54.73% | 66.84% | -46.40% | -1.31 pp | -1.43 pp | 14/20 | 10/20 | -28.23 pp |
| Policy trees | 65.08% | 66.84% | -35.82% | +9.27 pp | -0.38 pp | 11/20 | 9/20 | -21.36 pp |

Without-best-month is the remaining paired excess after removing the
strongest calendar month's contribution. Short is the mean short-side
contribution. Declining stocks are an ex-post reporting cohort only.

| Model | Seed 11 | Seed 23 | Seed 37 | Mean costs | Decliners | Positive with short gains |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One session | 34.37% | 35.63% | 34.11% | $2368 | 3 | 0 |
| Daily + cash | 30.82% | 29.79% | 41.43% | $2418 | 3 | 0 |
| Daily L/S | 34.89% | 29.69% | 40.67% | $2968 | 3 | 0 |
| Separated + cash | 60.81% | 43.95% | 52.45% | $2706 | 3 | 2 |
| Separated L/S | 56.59% | 47.30% | 60.29% | $3648 | 3 | 2 |
| Policy trees | 54.45% | 71.97% | 68.83% | $2416 | 3 | 1 |

## Shorter listings

DOW and FOX start on the August 6, 2019 policy anchor. Holding returned 6.37%.
These two names do not share 2018 with the full-history panel and are
never pooled with it.

| Model | Net | Holding | Drawdown | Short | Ahead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Holding | 6.37% | 6.37% | -52.62% | — | — |
| One session | 24.06% | 6.37% | -49.75% | +0.20 pp | 2/2 |
| Daily + cash | 15.20% | 6.37% | -51.13% | +1.00 pp | 2/2 |
| Daily L/S | 15.65% | 6.37% | -52.11% | +4.11 pp | 1/2 |
| Separated + cash | 22.21% | 6.37% | -53.30% | +8.02 pp | 2/2 |
| Separated L/S | 30.82% | 6.37% | -52.05% | +10.61 pp | 2/2 |
| Policy trees | 26.15% | 6.37% | -32.05% | -1.13 pp | 2/2 |

## Ticker leaders

Leaders are descriptive. Ties keep every matching name. Holding can
lead a symbol.

| Panel | Symbol | Sector | Leader |
| --- | --- | --- | --- |
| complete | ADM | consumer_staples | directional-separated |
| complete | AMAT | technology | directional-daily |
| complete | AMD | technology | holding |
| complete | BBY | consumer_discretionary | holding |
| complete | CHTR | communication_services | directional-separated |
| complete | CI | health_care | cash-separated |
| complete | CMS | utilities | directional-separated |
| complete | CSX | industrials | directional-separated |
| complete | CVS | health_care | cash-separated |
| complete | DHI | consumer_discretionary | policy |
| complete | DLR | real_estate | cash-daily |
| complete | EMR | industrials | directional-separated |
| complete | ESS | real_estate | policy |
| complete | ETR | utilities | policy |
| complete | IP | materials | cash-separated |
| complete | MPC | energy | policy |
| complete | PSX | energy | cash-separated |
| complete | SCHW | financials | cash-daily |
| complete | SYY | consumer_staples | one |
| complete | TROW | financials | cash-separated |
| shorter | DOW | materials | one |
| shorter | FOX | communication_services | policy |

Colab CPU session `rl-stocks-cpu-b81c4f8901e5` replayed the frozen weights.
Replay SHA256 `646bbfe720b34f39fee191071af7e88e5b58c1226ea4b07b79c32965e3fff47a`.

No orders.
