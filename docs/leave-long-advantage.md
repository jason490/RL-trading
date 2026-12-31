# Cost-aware leave-long horizon advantage proposal

**Status:** Proposal and pre-registration design note (December 31, 2026).
**No model has passed multi-seed and prospective confirmation. No Colab session allocated, no fitting performed, and no orders placed.**

---

## 1. Core study direction

The next declared study should keep the **seven causal daily inputs** ([`daily_indicators_v1.json`](../configs/feature_sets/daily_indicators_v1.json)), the versioned **`open-hold-v1` simulation contract** ([`open_hold.py`](../src/rl_stocks/environment/execution/open_hold.py)), the **original 26-symbol panel**, and the **2018–2020 screening gates**, while changing **what the model is asked to learn**:

* **Learning question:** Starting from an inherited long holding-like position, does leaving that long position have a **positive cost-aware net advantage over a declared multi-session horizon $H$**?
* **Default action:** Stay **long** (`+1.0`) unless that learned cost-aware advantage is present.
* **Why this is a distinct scientific claim:**
  * [`hold-switch`](hold-switch.md) and [`short-permission`](short-permission.md) kept the 1-day gross close-to-close return forecast (`close_{t+1} / close_t - 1`) and only changed the post-hoc rule for when to flip or permit shorts.
  * [`holding-horizon`](holding-horizon.md) ran under the default simulator's forced 20-session exit (where `always_long` was capped at `43.28%`), predicted flat-start payoffs rather than the net value of *leaving an already-held long position*, and collapsed to zero switches under a bootstrap-deviation hurdle.
* **Hard governance boundaries:**
  * **PPO (and other RL arms) stay closed** until a supervised arm passes the declared screen.
  * **2026 observations and retired 2024+ bars stay strictly out of selection**, threshold choices, and hypothesis tuning. Reused 2021–2023 development episodes remain exploratory reporting only.
  * **Default `SimulationConfig` stays frozen.** If seed 11 fails the 2018–2020 screen, close the hypothesis without running seeds 23 or 37. No promotion and no broker orders follow from a development screen.

---

## 2. Diagnosis: why current `open-hold` models fail and why more indicators will not fix them

### Target-to-execution mismatch in closed `open-hold` screens

Every supervised `open-hold` study so far ([`open-hold-compare`](../results/open-hold-compare-2026-12-30/README.md), [`drawdown-exposure`](../results/drawdown-exposure-2026-12-31/README.md), [`spy-context`](../results/spy-context-2026-12-31/README.md), [`hold-switch`](../results/hold-switch-2026-12-31/README.md), and [`short-permission`](../results/short-permission-2026-12-31/README.md)) trained ridge regression on **next-session gross close-to-close return** (`nxt["close"] / bar["close"] - 1.`) in [`open_hold.py`](../src/rl_stocks/legacy_studies/training/supervised/open_hold.py):

1. **Untradable overnight segment in the training label:** A signal emitted after completed session $t$ (`close_t`) executes at **`open_{t+1}`** in [`simulator.py`](../src/rl_stocks/environment/execution/simulator.py). Half of `close_{t+1} / close_t - 1` (`close_t -> open_{t+1}`) occurs *before* the order fills, when an inherited long account and an exiting account still hold identical shares.
2. **Symmetric 1-day churn against positive equity drift:** Predicting noisy 1-day returns around zero caused `75.7` switches and `$7,922` in costs per account on 2018–2020 (versus `$546` for `always_long`), and **`241.1` switches / `$17,848` in costs** on exploratory 2021–2023 (`5.06%` net vs. `30.60%` holding).
3. **Post-hoc action wrappers still inherit 1-day noise:** Adding a `6 bps` switching hurdle in [`hold-switch`](../results/hold-switch-2026-12-31/README.md) still produced `19.0` switches on 2018–2020—missing the 2019 rising-year gate by `-8.71 pp` and the stock drawdown gate by `2.46 pp`—and `121.0` switches (`$10,244` costs, `-18.30 pp` excess) on 2021–2023.

### Why adding more indicators is rejected for this step

Across more than ten controlled feature ablations, adding indicators to a weak or misaligned target consistently failed or increased turnover:

| Tested feature family | Outcome | Primary failure mode |
| --- | --- | --- |
| [`SPY-context` on `open-hold`](../results/spy-context-2026-12-31/README.md) | Closed (seed 11: `41.31%` vs. `66.39%` control, `56.45%` holding) | Higher estimation variance raised costs from `$7,922` to `$10,609` and hurt stock/ETF returns |
| [`EMA/SMI` (+6 daily inputs)](../results/ema-smi-2026-12-27/README.md) | Closed (`0/3` seeds) | Forecast MSE worsened slightly; missed stock and ETF economic gates |
| [`SwingTrend` (+13 causal swing fields)](../results/swingtrend-2026-12-27/README.md) | Closed (`0/3` seeds) | Improved over 1-day ridge control (`47.10%` vs. `44.14%`) but trailed holding (`56.45%`) |
| [`Sector leads`](../results/sector-leads-2026-12-30/README.md) & [`Stock breadth`](../results/breadth-risk-2026-12-28/README.md) | Closed (`0/3` seeds) | Cross-sector inputs increased out-of-fold squared error by `0.82%` (`+13.32%` all-sector) |
| [`Lagged VIX`](../results/vix-risk-2026-12-29/README.md) & [`Treasury rates`](../results/treasury-context-2026-10-26/README.md) | Closed (`0/3` seeds / screen failed) | Negligible incremental gain over price/volatility; severe RL final-weight deterioration |
| SEC filings & news sentiment | Disabled pending source gates | Flow pilot missed coverage (`65.83% < 80%`); historical price-series/publication links unresolved |

The existing seven features (`return_1`, `volatility_20`, `ema_20_ratio`, `ema_50_ratio`, `rsi_14`, `atr_14_ratio`, `relative_volume_20`) already span short-term return, medium-term trend, momentum, volatility, range, and relative volume. Fixing **what the model predicts** comes before testing any new input family.

---

## 3. Concrete design recommendations for the leave-long horizon study

### 3.1 Align labels strictly to executable `open_{t+1}` fills and purge overlapping horizons

At decision bar $t$ (`close_t`), any change from a long holding-like position takes effect at **`open_{t+1}`** and spans a declared horizon of $H$ sessions to **`open_{t+1+H}`**:

* **Stay-long baseline return $R_{\text{long}, t}^{(H)}$:** Executable cumulative return of remaining fully long from `open_{t+1}` to `open_{t+1+H}`, including dividends and split adjustments, with **zero switching cost**.
* **Leave-long counterfactuals:** Deduct actual round-trip transaction friction (`fee_bps = 1.0`, `impact_bps = 2.0`, i.e., `3 bps` per one-way leg) required to leave long at `open_{t+1}` and restore long exposure at `open_{t+1+H}`:
  * **Exit to cash (defensive flat):** Pays `6 bps` round-trip (`long -> cash -> long`), earns zero return while flat.
  * **Reverse to short:** Pays `12 bps` round-trip (`long -> short -> long`, two full notional reversals), accrues `borrow_rate = 0.03` (`3%/year` prorated over held short sessions), and pays any cash dividends occurring on `[t+1, t+1+H]`.
* **Strict fold purging:** An observation at session $t$ is eligible for training **only after `open_{t+1+H}` (or session `t+1+H` close) is strictly prior to the fold cutoff** (`< 2018-01-01`, `< 2019-01-01`, `< 2020-01-01` for expanding annual fits; `<= 2020-12-02` for the frozen development fit). No future prices may cross a fold boundary.

### 3.2 Separate defensive `cash` exits from `short` reversals (`{long, cash, short}`)

Forcing every exit from long to be a `-1.0` short reversal caused the worst rising-year and rebound losses in closed `open-hold` screens (`12 bps` round-trip friction plus short-squeeze exposure during 2019, late-2020, and 2021). Conversely, dropping shorts completely prevents profiting on sustained decliners ([`short-side.md`](short-side.md)).

Train **two paired cost-aware horizon advantage targets** on the same seven standardized inputs:

$$A_{\text{cash}, t}^{(H)} = R_{\text{cash}\to\text{long}, t}^{(H)} - R_{\text{long}, t}^{(H)}, \qquad A_{\text{short}, t}^{(H)} = R_{\text{short}\to\text{long}, t}^{(H)} - R_{\text{long}, t}^{(H)}$$

With protective coordinates held fixed at `[1.0, 1.0, 1.0]` to match the `open-hold` control:

1. **Default `long` (`+1.0`):** Requested whenever $\max\big(\hat{A}_{\text{cash}, t}^{(H)}, \hat{A}_{\text{short}, t}^{(H)}\big) \le 0$.
2. **Defensive `cash` (`0.0`):** Requested when $\hat{A}_{\text{cash}, t}^{(H)} > 0$ and $\hat{A}_{\text{cash}, t}^{(H)} \ge \hat{A}_{\text{short}, t}^{(H)}$. This cuts ETF and stock drawdowns without taking short-squeeze risk during V-shaped rebounds.
3. **Active `short` (`-1.0`):** Requested only when $\hat{A}_{\text{short}, t}^{(H)} > \max\big(0, \hat{A}_{\text{cash}, t}^{(H)}\big)$—meaning expected downside over $H$ sessions exceeds `12 bps` round-trip costs, borrow drag, and sitting in cash.

*(State-aware continuation refinement: if the account is already flat or short from a prior exit, only the remaining return-to-long leg is unpaid, or the declared rule can evaluate fresh daily advantage against staying long with an explicit hysteresis band of `0` vs. remaining one-way exit cost—pick **one** fixed rule in the protocol JSON before fitting, with no tuning.)*

### 3.3 Guard against collapsing to `always_long`

A subtle quantitative constraint from [`open-hold-compare`](../results/open-hold-compare-2026-12-30/README.md) must guide horizon and regularization choices:

* Under `open-hold-v1`, **`always_long` itself fails the 2018–2020 stock gates**: it returns `54.32%` on stocks (`-3.83 pp` excess vs. the `-2.0 pp` minimum) with `-39.48%` mean stock drawdown (`3.08 pp` worse than `-36.40%` holding, exceeding the `2.0 pp` allowance) because fixed `[1, 1, 1]` ATR stops and target zones trigger `3.50` stops and `4.92` scale-outs per account ([`execution-gap`](../results/execution-gap-2026-12-30/README.md)).
* In [`holding-horizon`](../results/holding-horizon-2026-12-26/README.md), stacking a `6 bps + 1 bootstrap SD` switching hurdle on shrunk 10-session ridge predictions caused **zero switches across 57,408 decisions**, reproducing `always_long` and failing automatically.
* **Design safeguard:**
  * Predeclare a single moderate swing horizon—**$H = 5$ sessions** (one trading week) is recommended over $H \ge 10$ so ridge shrinkage does not collapse predictions entirely into unconditional positive drift.
  * Do **not** double-count transaction costs by adding a second `6 bps + SD` hurdle on top of targets that already subtract full round-trip switching and borrow costs.

### 3.4 Unchanged screening gates and audit checks

Keep the exact 2018–2020 seed-11 screen gates used in [`hold_switch.json`](../configs/experiments/hold_switch.json) and [`short_permission.json`](../configs/experiments/short_permission.json):

* **Control reproduction:** Reproduce the published seven-feature `open-hold` sign-rule control (`66.39%` all-panel 2018–2020 mean net return) within `0.01 pp`.
* **Group return gates (2018–2020):** Stock mean excess $\ge -2.0\text{ pp}$, ETF mean excess $\ge -2.0\text{ pp}$, and median stock excess $\ge -2.0\text{ pp}$ versus matched holding.
* **Drawdown gates (2018–2020):** Stock mean max drawdown and ETF mean max drawdown each no worse than matched holding by more than `2.0 pp`.
* **Rising-year gate (2018–2020):** Mean excess $\ge -2.0\text{ pp}$ in every training year with positive holding return (`2019` and `2020`).
* **Diagnostics (reporting-only):** Report switches, dollar costs, long/short P&L reconciliation, declining-stock joint positive total and short P&L counts, and exploratory 2021–2023 results without using them for selection.

### 3.5 Zero-commission broker context (Alpaca, Fidelity, Schwab)

Target deployment platforms (**Alpaca, Fidelity, and Charles Schwab**) charge **$0 ticket commissions** on standard US stock and ETF orders. That affects cost interpretation and future sensitivity reporting as follows:

* **Zero commission is not zero execution friction:** In [`portfolio.py`](../src/rl_stocks/environment/accounting/portfolio.py) and [`simulation.md`](simulation.md), two-thirds of the modeled per-leg transaction drag is **half-spread plus next-open slippage** (`impact_bps = 2.0`, i.e., `4 bps` round-trip `long -> cash -> long` and `8 bps` round-trip `long -> short -> long`), alongside mandatory US regulatory sell fees (SEC Section 31 / FINRA TAF, `< 0.3 bps` on sells), short borrow (`borrow_rate = 0.03`), and short dividend obligations. Even at `fee_bps = 0.0`, high-turnover 1-day switching and wrong-way rising-year whipsaws remain destructive—so a **cost-aware leave-long horizon target remains essential**.
* **Keep `open-hold-v1` (`fee_bps = 1.0, impact_bps = 2.0`) frozen for screening:** Do not lower `fee_bps` to `0.0` during candidate screening. Keeping `open-hold-v1` unchanged avoids confounding a looser cost model with the new learning target, preserves exact reproduction of the `66.39%` `open-hold` control, and treats the extra `1 bp/leg` as a conservative buffer against spread widening during volatile opens.
* **Post-screen zero-commission diagnostic & platform differences:** Only *after* a candidate passes the `open-hold-v1` multi-seed gates, add a reporting-only `fee_bps = 0.0, impact_bps = 2.0` replay (never used to rescue a failed gate). Keep `cash_rate = 0.0` during screening so broker cash-sweep yields (e.g., Fidelity money-market sweep vs. Alpaca/Schwab default cash) cannot mask weak timing. For execution architecture, Alpaca (already targeted via `alpaca-py`) and Schwab offer retail APIs, whereas Fidelity lacks a public retail order API and would consume daily frozen local shadow signals manually if used.

---

## 4. Disciplined follow-up queue (do not stack changes)

Execute one bounded hypothesis at a time on Colab CPU with minute metering and verified teardown:

1. **Declare and run the 7-feature linear ridge leave-long horizon screen ($H = 5$, seed 11):**
   * Isolates the change in supervised learning objective against the closed 1-day `open-hold` ridge, `hold-switch`, and `short-permission` studies.
   * Run confirmation seeds `23` and `37` **only** if seed 11 passes every 2018–2020 window and rising-year gate.
2. **If linear ridge under-fires on tail crash regimes (queued, separate hypothesis):**
   * Leaving a long equity position is fundamentally an **asymmetric regime interaction** (elevated `volatility_20` / `atr_14_ratio` combined with negative `ema_20_ratio` / `ema_50_ratio` trend breakdown), whereas linear ridge assumes additive symmetry across quiet rallies and crashes.
   * Only if Step 1 fails due to linear compression, test a single regularized shallow interaction or asymmetric loss model on the **same seven inputs and same cost-aware horizon target**—still without adding new indicator families.
3. **Only after a supervised arm passes multi-seed (`11, 23, 37`) development checks:**
   * Freeze weights and register **prospective shadow confirmation** ([`shadow-inference.md`](shadow-inference.md)) on fresh unseen sessions before considering any RL (`PPO`/`SAC`) comparison or paper execution.
