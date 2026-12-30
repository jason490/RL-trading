# `rl-stocks` Strategic & Quantitative Audit: Path to Low-Risk, Benchmark-Beating RL Performance

## 1. Executive Verdict: Is the Current Route the Most Efficient Route?

**No.** The repository has **exceptional scientific and causal data-engineering rigor**—point-in-time availability tracking, forward-only split continuity, strict train-only normalization fitting, 20-session boundary purging, multi-seed evaluation (`11, 23, 37`), immutable SHA-256 dataset/bundle manifests, and honest preservation of negative results. Keep 100% of that causal discipline.

However, **both the quantitative problem formulation and the research execution workflow are on a structurally inefficient route** that virtually guarantees end-to-end RL will fail to beat buy-and-hold with low risk:

1. **Quantitative Formulation Trap:** After **100+ controlled studies** across PPO, Recurrent PPO, SAC, GRU-SAC, TQC, CrossQ, TD3, TRPO, MLPs, Extra Trees, Policy Trees, Residual Boosting, VIX, Treasury yields, SEC filings, and Sector ETFs, **0 models have passed multi-seed return, drawdown, and time-concentration gates**. This is not because you haven't found the right optimizer tweak—it is because **isolated single-ticker daily timing inside a simulator with forced 20-day liquidations, mandatory take-profit caps, unpenalized log-return rewards, and non-tradable sector ETFs handicaps any learned policy by >13 percentage points before learning even begins**, while forfeiting all multi-sector portfolio diversification.
2. **Engineering Velocity Bottleneck:** `src/rl_stocks/runtime/colab/jobs.py` has grown to **51 hardcoded `elif plan.get("version") == ...` branches**, `src/rl_stocks/training/runner.py` embeds **~20 study-specific SHA-256 dispatch blocks**, and `src/rl_stocks/training/` + `scripts/` contain **~200 single-use study wrapper files**. Testing one new feature or reward idea requires writing 6–10 boilerplate modules and provisioning remote Colab sessions even for 3-second CPU fits.

### Empirical Root-Cause Summary (From Measured Repository Evidence)

| Bottleneck | Exact Code Location | Measured Evidence in `results/` | Why It Blocks "High Return + Low Risk vs. Buy & Hold" |
| :--- | :--- | :--- | :--- |
| **1. Isolated 1-Ticker Episodes (No Portfolio Diversification)** | `environment/trading/env.py`, `evaluation/runner.py`, `configs/universes/sector_research.json` | Every study averages 26 or 111 *separate* `$100k` 1-symbol accounts and averages *each symbol's standalone max drawdown* (`-32%` to `-43%`). Sector ETFs (`XLC..XLU`) are `"role": "context"`, not tradable. | You cannot diversify drawdown inside a 1-stock account or rotate capital out of Tech (`XLK`) into Staples (`XLP`), Utilities (`XLU`), Treasuries (`IEF`/`SHY`), or Gold (`GLD`). |
| **2. Simulator Handicaps (+13.17 pp Headwind vs. Holding)** | `environment/execution/simulator.py:45-105`, `risk/decisions.py:35-59`, `accounting/portfolio.py` | In `feasible-references-2026-10-31`, an **always-long reference** inside `Simulator` earned **43.28%** vs. **56.45%** Buy-and-Hold (**-13.17 pp** overall; **-14.30 pp** on stocks). In `sector-diagnostics-2026-12-29`, **30.68 of 37.22 flat sessions** came from the forced 20-day exit. | Forced liquidation every 20 days (`max_holding=20`) dumps winners at the close, misses overnight equity drift (~5% of nights), and pays `6 bps` round-trip churn. Mandatory `near`/`far` caps (`<= 8–12 ATR`) cut right-tail winners while stops absorb full left-tail gaps. Cash earns `0.0%` interest. |
| **3. Train vs. Gate Objective Mismatch** | `environment/rewards/equity.py:12-19` vs. `docs/research-loop.md` gates | `Separated Ridge L/S` beat holding by **+13.64 pp** (`70.09%` vs `56.45%`) on the 26-asset panel and **+14.80 pp** (`44.94%` vs `30.14%`, 61/85 stocks) out-of-sample, but **failed the +2.0 pp drawdown gate** (`-38.61%` vs `-36.05%`). | Models train on pure unpenalized $\log(E_t / E_{t-1})$ (which ignores downside variance and drawdown) and trade 100% notional even when realized volatility spikes 5× (March 2020), then get rejected on max drawdown. |
| **4. End-to-End RL Overfitting on Low-SNR Daily Bars** | `rl/ppo/config.py`, `rl/sac/config.py`, `training/runner.py:216`, `scripts/remote_train.py:260` | Universal early-peak / late-collapse across RL studies: `SAC` `32.31% (10k)` $\to$ `30.01% (100k)` (and `30.78%` $\to$ `-11.30%` at `250k` with sectors); `GRU-SAC` `31.28% (10k)` $\to$ `12.92% (100k)`; `Treasury PPO` `26.51%` $\to$ `-4.56%`. | Daily return SNR is ~0.04 ($R^2 < 0.002$). Unconstrained 4D continuous RL (`n_envs=1`, PPO `10 epochs` on 1–2 stock windows, `ent_coef=0.0`, $\gamma=0.99$) memorizes 2010–2020 calendar noise instead of invariant cross-sectional risk premia. |
| **5. Static Global Z-Scoring & Unanchored Sector Vectors** | `data/generation/datasets.py:11-36`, `features/sectors/rotation.py` | `treasury-context-2026-10-26` collapsed to `-4.56%` in 2021–2023; `sector-leads-2026-12-30` worsened RMSE by `+0.82%` (and `+13.32%` with all 11 sectors). | Fitting one static mean/std on 2010–2020 ZIRP data makes 2022–2023 5% yields $+6\sigma$ out-of-distribution. Feeding 55 raw sector features without stock-to-sector affinity (`use_classifications=False`) lets MLPs memorize dates rather than sector-relative value. |
| **6. One-Off Study Boilerplate Explosion** | `runtime/colab/jobs.py`, `training/runner.py`, `scripts/*` | ~200 study-specific Python modules and 51 hardcoded job-plan versions. | High cognitive/code overhead per hypothesis slows down clean architectural pivots while duplicating logic across studies. |

---

## 2. Strategic Pivot: What the Optimal Route Looks Like

To achieve **high net returns, low drawdown/volatility, and reliable outperformance over Buy-and-Hold using sectors and indicators**, pivot from **"1-ticker black-box RL stop/target guessing"** to a **Hierarchical, Volatility-Managed, Cross-Sector Portfolio Architecture**:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ LAYER 0: Stationary Causal Feature & Cross-Sectional Factor Engine          │
│  • Rolling 252d / Cross-Sectional Rank Normalization (zero regime OOD)      │
│  • Overnight vs. Intraday Tug-of-War (proven Separated Ridge alpha core)    │
│  • Yang-Zhang OHLC Vol, Vol Term Structure, Downside Semivariance, VRP      │
│  • Empirical Rolling Sector/Market Betas & Idiosyncratic Residuals          │
│  • Cyclical-vs-Defensive Spread, Sector Dispersion, Breadth, MOVE/VIX       │
└───────────────────────────────────────┬─────────────────────────────────────┘
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ LAYER 1: Out-of-Fold Shrinkage Alpha & Risk Forecasters (High Bias / Low Var)│
│  • Regularized Cross-Sectional Rank / Ridge / ElasticNet Expected Excess    │
│  • Causal Realized + Implied Portfolio Covariance & Vol Forecast (Σ_t)      │
└───────────────────────────────────────┬─────────────────────────────────────┘
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ LAYER 2: Residual Cross-Sector RL Portfolio Allocator (Low-Dim State/Action)│
│  • Simultaneous Universe: 11 Sector ETFs + Broad ETFs + Defensive Sleeves   │
│    (XLK..XLU, SPY/QQQ/IWM, IEF/TLT, SHY/BIL, GLD) -> Stage 2 Top-K Stocks  │
│  • Base Anchor: Volatility-Targeted Equal/Risk-Parity Portfolio (w_base,t)  │
│  • RL Action: Active Sector/Asset Tilts Δw_t + Defensive Cash/Bond Shift    │
│  • Execution: Rebalance Deadband (|Δw| > δ), No 20-Day Forced Dump,         │
│    No Hard Upside Cap, Risk-Free T-Bill Yield on Cash                       │
│  • Objective: Differential Sortino + Drawdown Penalty + Active Excess Return│
└─────────────────────────────────────────────────────────────────────────────┘
```

Why does this route work where 100+ raw single-ticker RL experiments failed?
1. **Volatility-Managed Baseline Already Cuts Drawdown 30–50%:** Scaling equity exposure inversely to causal realized/implied volatility ($\min(1, \sigma_{\text{target}} / \hat{\sigma}_t)$) dramatically shrinks crash drawdowns (March 2020, 2022 bear market) while preserving bull-market compounding (Moreira & Muir, *Journal of Finance* 2017).
2. **True Multi-Sector & Safe-Haven Rotation:** Instead of choosing between holding one stock, 0%-yield cash, or a high-risk naked short, the agent continuously rotates capital toward leading sectors (`XLK`, `XLI`, `XLF` in expansions; `XLP`, `XLU`, `XLV`, `XLE`, `GLD`, `SHY`/`IEF` in inflationary or risk-off regimes).
3. **Residual RL Prevents Policy Collapse:** Because the RL policy outputs bounded tilts $\Delta w_\theta(s_t)$ around a sound volatility-managed benchmark $w_{\text{base},t}$, untrained or regularized policies default to a low-risk, positive-Sharpe portfolio rather than collapsing to `-11%` at 100k–250k steps.

---

## 3. Pillar 1: Fix the Environment, Execution Simulator, and Universe

### 3.1 Build a Synchronous Multi-Asset Portfolio Environment (`PortfolioTradingEnv`)
Currently, `TradingEnv` (`src/rl_stocks/environment/trading/env.py`) steps through **one ticker per episode** with `action_space = Box(-1, 1, shape=(4,))`.
* **New Environment Contract:** Step synchronously across a timestamp-aligned panel of $N$ assets on each NYSE session $t$:
  * **Stage 1 Tradable Core (Zero Survivorship Bias, High Liquidity, Pure Sector/Macro Alpha):**
    * **11 Select Sector SPDR ETFs:** `XLK, XLF, XLV, XLE, XLI, XLP, XLU, XLY, XLB, XLRE, XLC` (promote from `"role": "context"` to `"role": "tradable"`, using mask-aware simplex masking prior to `XLRE` 2015-10-08 and `XLC` 2018-06-19 inception—or backfill pre-inception sector proxies `IYR` for Real Estate and `VOX`/`IYZ` for Telecom/Comm Services with explicit provenance!).
    * **3–4 Broad Factor/Index ETFs:** `SPY, QQQ, IWM` (optional `USMV` / `SPLV` low-vol factor).
    * **3 Defensive / Non-Equity Regime Sleeves:** `SHY` or `BIL` (1–3M / 1–3Y T-Bills, earning true risk-free carry), `IEF` or `TLT` (7–10Y / 20Y+ Treasuries for deflationary crash hedging), and `GLD` (Gold for inflationary/rate-shock bear markets like 2022 when both stocks and bonds fell).
  * **Action Space:** Continuous logits $a_t \in [-1, 1]^{N+1}$ mapped via temperature-controlled softmax (plus optional capped market-neutral or index-hedge short sleeve, default **long-only multi-asset rotation** $w_t \in \Delta^{N+1}$, $\sum_{i=0}^N w_{i,t} = 1, w_{i,t} \ge 0$, with concentration cap $w_{i,t} \le w_{\max}$, e.g. `0.25` per sector, `1.00` for defensive `SHY`/`BIL`).
  * **Why Disable Naked Single-Stock Shorting Initially?** Across your entire results ledger (`short-side-2026-10-19`, `policy-trees-2026-12-30`, `sector-diagnostics-2026-12-29`), naked shorting individual stocks lost money in almost every regime except a handful of crash days (March/June 2020) and inflated max drawdown during rebounds. Rotating into `SHY`/`IEF`/`GLD`/`XLP`/`XLU` (or shorting *only* a broad index hedge `SPY`/`IWM` up to `-25%` net beta in confirmed high-vol downtrends) achieves superior downside protection without unbounded short-squeeze skew.

### 3.2 Eliminate the Four Hard-Coded Simulator Handicaps (`simulator.py` & `decisions.py`)
Keep the current `Simulator` frozen for historical reproduction tests, and introduce `PortfolioSimulator` (or `SimulationConfigV2`) fixing four costly distortions:

1. **Remove Mandatory 20-Session Forced Liquidation (`max_holding = 20` in `simulator.py:103-105`):**
   * *Problem:* Forcing `self.trade(0, bar.close, ..., "holding_limit")` every 20 sessions even when the policy still requests the exact same direction accounted for **30.68 of 37.22 flat closes** in `sector-diagnostics-2026-12-29`, forfeiting ~5% of annual overnight carry and paying unnecessary 6 bps round-trip fees.
   * *Fix:* Remove forced flat liquidation when desired exposure retains the same sign (`max_holding = None` in portfolio mode). Keep `holding_age` normalized in state (`min(age / 60, 1.0)`) so the agent can learn duration effects without forced round-trip churn.
2. **Eliminate Mandatory Tight Take-Profit Caps (`near` / `far` in `decisions.py:39-40`):**
   * *Problem:* Capping `near <= 8 ATR` (50% forced exit) and `far <= 12 ATR` (100% forced exit) truncates multi-month trend winners while Buy-and-Hold compounds them indefinitely.
   * *Fix:* Let portfolio weights + daily volatility scaling govern position size, or replace fixed upside caps with an **optional Chandelier / ATR Trailing Stop** (`highest_high_since_entry - k * ATR`) that protects open profits *without* capping right-tail trend winners.
3. **Fix `gap_invalid_geometry` Entry Cancellations (`decisions.py:55-59`, `simulator.py:82-83`):**
   * *Problem:* Computing absolute `stop`/`near` dollar prices from *yesterday's close* before observing *today's open* causes valid entries to abort whenever overnight news gaps price past yesterday's proposed threshold.
   * *Fix:* Express protective offsets relative to the **actual execution fill price** (`fill_open - stop_atr_mult * atr_prev`), and enforce gap risk via position-size scaling rather than silently dropping breakouts.
4. **Add a Rebalance Deadband (`no_trade_band`) & Risk-Free Cash Yield (`portfolio.py`):**
   * *Problem:* In `decisions.py:35`, `int(abs(a[0]) * equity / reference)` trades tiny share deltas every day even when `a[0]` is constant, and continuous Gaussian RL outputs jitter daily. Meanwhile, `Portfolio.cash` earns `0.0%` interest across 2010–2026.
   * *Fix:*
     * **Hysteresis / No-Trade Zone:** Only execute a rebalance on asset $i$ when $|w_{i,t}^{\text{target}} - w_{i,t}^{\text{drifted}}| > \delta$ (e.g., $\delta = 0.025$ per asset or $\frac{1}{2}\|w_t^{\text{target}} - w_t^{\text{drifted}}\|_1 > 0.05$), **unless** the trade is an emergency risk-off de-leveraging step.
     * **Cash Sweep Yield:** Credit daily risk-free interest on positive free cash using the causal lagged 3-month / 2-year Treasury rate (`r_cash,t / 252`) or invest the cash weight directly into `SHY`/`BIL` bars (which automatically captures dividend total return!).

---

## 4. Pillar 2: How to Use Sectors Properly (Fixing `sector_rotation` & `sector-leads`)

Your recent experiments revealed two crucial clues about sectors:
* In `sector-diagnostics-2026-12-29`, swapping sector blocks flipped **17.67%** of SAC action signs, yet the 250k sector SAC model collapsed from `30.78%` to `-11.30%`.
* In `sector-leads-2026-12-30`, dumping 6 lagged features × 11 sectors (`66` dense collinear inputs) into Ridge *increased* RMSE by `+0.82%` (`+13.32%` with all 11 sectors).

**Why did both fail?**
1. **The Anonymous Stock Problem:** When `--sector-labels` is disabled (because static Yahoo sector snapshots cannot be backdated pre-2020), single-stock episodes receive 55 macro sector numbers **without knowing which sector the traded stock belongs to**. Worse, those 55 numbers are identical across all 26 stock episodes on date $t$, turning them into a **calendar-date memorization key** for a 64×64 neural net!
2. **Dense Pairwise Collinearity:** All 11 equity sectors share a massive first principal component (SPY market beta) plus 2–3 macro factors (rates/duration, cyclical growth, commodities/inflation). Estimating $11 \times 11$ unconstrained lead-lag weights on 735 daily rows drowns weak lead-lag effects in estimation variance.

### Concrete Sector Improvements

#### 4.1 Causal Statistical Sector Affinity (Solves Missing Historical GICS Labels Instantly)
You **do not** need a commercial historical GICS database to connect a stock to its sector(s). Compute **causal rolling factor loadings** at every session $t$ using strictly past 60 and 126 sessions:
* Regress stock $i$'s daily excess returns $r_{i,\tau} - r_{\text{SPY},\tau}$ against the excess returns of the active sector ETFs $r_{s,\tau} - r_{\text{SPY},\tau}$ using non-negative Ridge / simplex-constrained least squares ($\beta_{i,s,t} \ge 0, \sum_s \beta_{i,s,t} \le 1.5$):
  $$r_{i,\tau} = \alpha_{i,t} + \beta_{i,\text{mkt},t} r_{\text{SPY},\tau} + \sum_{s=1}^{S} \beta_{i,s,t} (r_{s,\tau} - r_{\text{SPY},\tau}) + \epsilon_{i,\tau}$$
* **What this gives you causally on every bar (zero lookahead, handles corporate pivots like AMZN/META/TSLA naturally):**
  1. **Stock's Matched Sector Momentum:** $\sum_s \hat{\beta}_{i,s,t} r_{s, t-20:t}$ (how the stock's actual peer basket performed over 5/20/60 days).
  2. **Idiosyncratic Residual Return & Z-Score:** $\epsilon_{i,t}$ over 5 days (short-term mean-reverting residual!) and 20–60 days (idiosyncratic earnings/fundamental drift!).
  3. **Explained Sector $R^2_{i,t}$ & Market $\hat{\beta}_{i,\text{mkt},t}$:** Tells the risk engine whether the stock is currently macro-driven ($R^2 > 0.65$) or idiosyncratic ($R^2 < 0.20$), and scales high-beta stocks down automatically in risk-off regimes.

#### 4.2 Compress 55 Raw Sector Channels into 6 Orthogonal Sector-Regime Factors
Instead of feeding 55 correlated sector columns into an MLP, feed **6 compact, economically orthogonal cross-sector composites** (plus per-sector relative scores in the multi-asset allocator):
1. **Cyclical vs. Defensive Rotation Spread (`20d` & `60d`):**
   $$\text{CycDef}_{L} = \frac{1}{4}(r_{\text{XLK},L} + r_{\text{XLY},L} + r_{\text{XLI},L} + r_{\text{XLF},L}) - \frac{1}{3}(r_{\text{XLP},L} + r_{\text{XLU},L} + r_{\text{XLV},L})$$
   *(Persistently negative `CycDef` is one of the earliest institutional warnings of risk-off transitions before SPY breaks trend.)*
2. **Real-Asset / Inflation Factor vs. Duration Growth (`20d` & `60d`):**
   $$\text{InflSpread}_{L} = \frac{1}{2}(r_{\text{XLE},L} + r_{\text{XLB},L}) - \frac{1}{2}(r_{\text{XLK},L} + r_{\text{XLRE},L})$$
   *(Directly captures the 2022 inflation/rate-shock regime where `XLE` gained +60% while `XLK`/`SPY`/`TLT` fell -20% to -35%.)*
3. **Rate-Sensitive Sector Pressure:**
   $$\text{RateStress}_{20} = \frac{1}{2}(r_{\text{XLU},20} + r_{\text{XLRE},20}) - r_{\text{SPY},20}$$
4. **Cross-Sector Return Dispersion:**
   $$\text{SecDisp}_{20} = \text{std}_{s \in \text{ReadySectors}}\left(r_{s,20}\right)$$
   *(High dispersion + moderate VIX = strong sector-rotation alpha environment; low dispersion + spiking VIX = correlation-1 liquidation shock $\implies$ shift to `SHY`/`GLD`.)*
5. **Sector Breadth (% of Ready Sectors Above Their Causal 50-Day & 200-Day EMA):** Smooth bounded `[0, 1]` regime health gauge.
6. **Cross-Sectional Sector Momentum Rank + Vol-Scaled Trend ($r_{s, 60} / \sigma_{s, 60}$):** For each sector $s$ in `PortfolioTradingEnv`, score its risk-adjusted 20d/60d/126d momentum **cross-sectionally ranked** across available sectors on session $t$.

#### 4.3 Permutation-Equivariant Cross-Asset Network (`SetAttention` / Shared Asset Tower)
In `PortfolioTradingEnv`, **never concatenate** $N$ assets into a flat $N \times F$ vector fed into a dense `Linear(N*F, 64)` layer! A dense layer assigns separate weights to slot 3 (`XLE`) vs. slot 9 (`XLK`), inviting historical regime overfitting.
* Instead, pass each asset's feature vector $x_{i,t} \in \mathbb{R}^F$ (own indicators + cross-sectional ranks + global macro context $m_t$) through **one shared weight-tied encoder** $h_{i,t} = \phi_\theta(x_{i,t}, m_t) \in \mathbb{R}^{32}$, optionally followed by **1 lightweight Cross-Asset Self-Attention layer** (or cross-sectional mean/max pooling subtraction $h_{i,t} - \frac{1}{N}\sum_j h_{j,t}$) and a **shared scalar logit head** $z_{i,t} = w_\theta^\top \tilde{h}_{i,t}$.
* **Benefits:**
  * Parameter count drops to **~4,000–8,000 parameters total** regardless of whether $N = 15$ ETFs or $N = 111$ stocks!
  * Naturally handles variable-size universes (`XLRE` entering in 2015, `XLC` in 2018, or expanding from 26 to 132 stocks) via simple attention/softmax masking—zero re-initialization hacks needed!

---

## 5. Pillar 3: High-Signal Indicators & Regime-Stationary Normalization

### 5.1 Fix `Normalizer`: Replace Static 2010–2020 Global Z-Scores with Rolling & Cross-Sectional Scaling
Look at `Normalizer.fit` in `src/rl_stocks/data/generation/datasets.py:20-30`: every continuous feature is standardized using a single static `mean` and `pstdev` over `2010–2020`.
* **Why this broke `Treasury`, `VIX`, and `Volatility` features on 2021–2023 validation:**
  * `2010–2020` was a Zero-Interest-Rate Policy (ZIRP) decade (`2Y Treasury` mean $\approx 0.9\%$, std $\approx 0.7\%$). In `2022–2023`, `2Y Treasury` hit `5.2%` ($z > +6.0$), pushing MLP/LSTM hidden units into saturated, untrained regions.
* **Two-Rule Stationary Normalization Standard:**
  1. **Asset-Level Indicators $\to$ Cross-Sectional Rank / Robust Z-Score on Session $t$:** Across all ready tradable instruments on session $t$, map each raw indicator $x_{i,t}$ to its centered percentile rank $u_{i,t} = 2 \cdot \frac{\text{rank}(x_{i,t}) - 1}{N_t - 1} - 1 \in [-1, 1]$ (alongside a winsorized rolling time-series z-score). Cross-sectional ranks have **identical distribution `Uniform[-1, 1]` in 2010, 2020, 2022, and 2026**—zero covariate shift!
  2. **Global Macro / Index Features $\to$ Causal Rolling 252-Session Z-Score & Percentile:** Normalize VIX, MOVE, Treasury yields/slopes, and market breadth using a strictly trailing 252-session window (with a 63-session minimum warmup and `[-4, +4]` smooth `tanh` soft-clipping).

### 5.2 Upgrade the Indicator Suite (Grounded in Documented Premia & Your Own `Separated Ridge` Discovery)
Your strongest empirical discovery so far is in `results/sector-diagnostics-2026-12-29`: **decomposing returns into Overnight (`close[t-1] -> open[t]`) and Intraday (`open[t] -> close[t]`)** lifted out-of-sample 85-stock returns from `29.02%` (`Daily L/S`) to `44.94%` (`Separated L/S`, vs. `30.14%` holding). Build directly on that edge and pair it with orthogonal risk/regime indicators:

| Family | Specific Causal Indicators to Implement | Financial / Statistical Rationale |
| :--- | :--- | :--- |
| **1. Overnight vs. Intraday Flow Asymmetry** *(Proven Repo Alpha)* | • ATR-normalized overnight vs. intraday drift (`5d, 20d, 60d`): $\frac{1}{L}\sum \frac{\ln(O_\tau / C_{\tau-1})}{\text{ATR}_{\tau-1}/C_{\tau-1}}$ and $\frac{1}{L}\sum \frac{\ln(C_\tau / O_\tau)}{\text{ATR}_{\tau-1}/C_{\tau-1}}$<br>• **Tug-of-War Spread:** `overnight_20 - intraday_20` (and its cross-sectional rank) | Institutional accumulation vs. retail overnight sentiment divergence (Lou, Polk & Skouras, 2019). Persistent positive overnight + negative intraday signals mean-reversion risk; aligned overnight + intraday confirms institutional trend. |
| **2. Range-Based Volatility & Asymmetric Risk** | • **Yang-Zhang 20d OHLC Volatility ($\sigma^{\text{YZ}}_{20}$):** combines overnight jumps + Rogers-Satchell intraday range (~7× more efficient than close-to-close `pstdev` in `features/price/indicators.py`)<br>• **Vol Term Structure:** $\sigma^{\text{YZ}}_{5} / \sigma^{\text{YZ}}_{20}$ and $\sigma^{\text{YZ}}_{20} / \sigma^{\text{YZ}}_{60}$<br>• **Downside Semivariance Ratio:** $\sqrt{\sum r_-^2} / \sqrt{\sum r^2}$ over 20/60d | Fast vol expansion ($\sigma_5 / \sigma_{60} > 1.3$) detects regime breaks 5–10 sessions earlier than 20-day close-to-close std, enabling rapid risk-off de-leveraging before deep drawdowns develop. |
| **3. Multi-Horizon Risk-Adjusted Momentum & Residual Reversal** | • **Volatility-Scaled Momentum (`21d, 63d, 126d, 252-21d`):** $\frac{r_{i, t-L:t}}{\sigma^{\text{YZ}}_{i,60} \sqrt{L}}$<br>• **5-Day Sector-Neutral Idiosyncratic Reversal:** $-\frac{\sum_{k=0}^4 \epsilon_{i, t-k}}{\sigma_{\epsilon, 20} \sqrt{5}}$<br>• **Trend Efficiency (Kaufman Efficiency Ratio `20d`):** $\frac{|C_t - C_{t-20}|}{\sum_{k=0}^{19} |C_{t-k} - C_{t-k-1}|}$ | Raw `ema_20_ratio` and `rsi_14` confuse noisy high-beta chop with clean trends. Dividing momentum by volatility + efficiency ratio isolates smooth institutional trends, while 5-day *idiosyncratic* reversal captures liquidity provision without fighting sector trends. |
| **4. Implied Volatility & Bond-Equity Stress (`VIX` + `MOVE` + `Treasury`)** | • **Variance Risk Premium (VRP):** $\text{VIX}_{t-1}^2 - (100\sqrt{252}\,\sigma^{\text{YZ}}_{\text{SPY}, 20})^2$<br>• **VIX 60d Rolling Z-Score & 5d Rate-of-Change**<br>• **Bond-vs-Equity Stress Ratio:** rolling z-score of $\text{MOVE}_{t-1} / \text{VIX}_{t-1}$<br>• **20d Change in 2Y Yield & 10Y–2Y Slope** (rolling 252d z-score, *never* raw static yield level!) | `vix-risk-2026-12-29` tested raw `log(VIX)` and `20d log change`. In options/macro finance, predictive power lies in the **VRP** (when realized vol overtakes VIX, $\text{VRP} < 0$, crash cascades accelerate!) and **yield velocity** ($\Delta y_{20\text{d}}$), not static yield levels. |
| **5. Liquidity & Volume-Price Confirmation** | • **Log Relative Dollar Volume Z-Score:** $\ln(\text{Vol}_t / \text{MedianVol}_{20})$ (fixes heavy right-tail skew of raw `relative_volume_20`)<br>• **Up-vs-Down Volume Asymmetry (`20d`):** $\frac{\sum_{r>0} V_\tau - \sum_{r<0} V_\tau}{\sum V_\tau}$<br>• **Amihud Illiquidity Shock (`20d / 252d`):** $\text{mean}_{20}(|r_\tau| / \text{DollarVol}_\tau)$ ratio | Distinguishes high-conviction institutional breakouts (high up-volume, shrinking Amihud illiquidity) from thin-liquidity bull traps and panic capitulation spikes. |
| **6. True Universe Breadth & Correlation Spike** | • **% of 107/132 Stocks > EMA50 & > EMA200**<br>• **Average Stock-to-SPY 20d Correlation ($\bar{\rho}_{20}$)**<br>• **20d High-Low Breadth Thrust:** fraction at 63d high minus fraction at 63d low | Expand `features/market/breadth.py` beyond 1-day return dispersion on 22 stocks. Spikes in average stock-SPY correlation ($\bar{\rho}_{20} > 0.65$) paired with falling `% > EMA50` identify systemic bear markets vs. benign sector rotations. |

---

## 6. Pillar 4: Reward Design, RL Architecture, and Training Algorithms

### 6.1 Align the Reward Function with Your Actual Goal ("High Return, Low Risk, Beats Buy & Hold")
`src/rl_stocks/environment/rewards/equity.py` currently rewards raw `math.log(current / previous)`. Because daily equity returns have positive drift and fat left tails, maximizing unpenalized log-return pushes exposure to `+100%` (or overfitted `-100%` crash bets) with ~35–45% drawdowns.

Introduce a **Risk-Adjusted Active Sortino + Drawdown-Shield Reward** (`reward_kind = "active_sortino_shield"`):

$$R_t = \underbrace{r_{p,t}^{\text{net}}}_{\text{Net log return after fees/slippage}} + \underbrace{\alpha_{\text{act}} \left(r_{p,t}^{\text{net}} - r_{b,t}^{\text{vol-bench}}\right)}_{\text{Active excess vs. Vol-Managed Benchmark}} - \underbrace{\lambda_{\text{down}} \max\!\left(0, -r_{p,t}^{\text{net}} - \tau\right)^2}_{\text{Asymmetric downside variance (Sortino)}} - \underbrace{\lambda_{\text{dd}} \max\!\left(0, \text{DD}_t - d_0\right) \cdot \Delta \text{DD}_t^+}_{\text{Incremental drawdown expansion penalty}}$$

* **Why each term is mathematically principled:**
  * **$r_{p,t}^{\text{net}}$ already deducts exact broker fees, half-spread/impact, borrow, and credits T-bill yield on cash**—no double-counting costs.
  * **Downside Semivariance Penalty ($\lambda_{\text{down}} \approx 15\text{–}30$, threshold $\tau = r_{f,t}/252$):** Unlike Sharpe/variance penalties that punish *upside* breakout surges (teaching the agent to prematurely dump winners!), a **Sortino / semivariance penalty** punishes *only* negative returns below the risk-free rate, directly raising the Sortino and Calmar ratios.
  * **Incremental Drawdown Expansion Penalty ($\Delta \text{DD}_t^+ = \max(0, \text{DD}_t - \text{DD}_{t-1})$ above buffer $d_0 = 0.05$):** Penalizes *worsening* an active drawdown beyond 5% (rather than penalizing the *level* of drawdown every day, which can trap an RL critic in permanent 0% cash after a loss!).
  * **Differential Sharpe / Sortino Alternative (Moody & Saffell, 2001):** Also implement online EMA Differential Sortino Ratio $\frac{d\,\text{Sortino}_t}{d\,r_{p,t}^{\text{net}}}$ as a drop-in reward option in `environment/rewards/`.

### 6.2 Decouple Deterministic Volatility Targeting from Residual RL Alpha
Do **not** ask RL gradient descent on 2,500 noisy daily bars to invent volatility targeting from scratch. Make **Volatility & Drawdown Risk Management an architectural layer** inside the policy-to-weight projection:

1. **Base Anchor Portfolio ($w_{\text{base},t}$):**
   * Compute causal portfolio volatility estimate $\hat{\sigma}_{p,t}$ using EWMA / Yang-Zhang covariance $\hat{\Sigma}_t$ across the $N$ assets.
   * Let the baseline anchor be **Inverse-Volatility Sector Parity** (each ready sector ETF weighted $\propto 1 / \hat{\sigma}_{s,t}^{\text{YZ}}$), scaled by target annualized volatility $\sigma_{\text{target}} = 12\%$ (with excess weight $1 - \min(1, \sigma_{\text{target}} / \hat{\sigma}_{\text{eq},t})$ automatically routed to the risk-free `SHY`/`BIL` cash sleeve!).
   * *Immediate Verification Benchmark:* Test this zero-parameter causal `VolManagedSectorParity` baseline first! Historically across 2010–2023 (including 2020 COVID crash and 2022 bear market), volatility-managed equity + T-bill carry cuts max drawdown from `-34%` to `~ -14% to -18%` while matching or beating SPY Sharpe by +0.25–0.40.
2. **Residual RL Policy ($\pi_\theta(s_t) \to \Delta w_t$):**
   * The RL actor outputs bounded active tilts $\Delta z_t \in [-1, 1]^{N+1}$ scaled by an active risk budget $\kappa \in [0.25, 0.50]$:
     $$w_t^{\text{raw}} = \text{proj}_{\Delta}\!\left(w_{\text{base},t} + \kappa \cdot \Delta w_\theta(s_t)\right)$$
   * Followed by **ex-ante portfolio vol enforcement**: if $\sqrt{252 \, (w_t^{\text{raw}})^\top \hat{\Sigma}_t w_t^{\text{raw}}} > \sigma_{\max}$ (e.g., `15%` annualized), scale risky weights down proportionally and shift the remainder into `SHY`/cash.
   * **Result:** Portfolio realized volatility and max drawdown are **bounded by construction** across every seed and unseen crash regime, while the RL policy focuses 100% of its capacity on **cross-sector relative outperformance and defensive regime timing**!

### 6.3 Fix the Specific RL Training & Hyperparameter Pathologies in `src/rl_stocks/`
If you continue training PPO / SAC / Recurrent policies, fix five concrete bugs/antipatterns in the current configs:

1. **Vectorize Training Across Multiple Synchronized/Diverse Environments (`n_envs = 8` or `16`):**
   * *Current issue:* `runner.py:216` instantiates a single `TradingEnv` (`n_envs = 1`) with `episode_steps = 512`, and `remote_train.py:260` overrides PPO to `n_steps = 1000, batch_size = 50`. That means **each PPO update sees < 2 episodes (1–2 random tickers/years)** and runs **10 gradient epochs** (`200` minibatches!) on that tiny correlated trajectory—catastrophically overfitting to whichever year/stock was just sampled!
   * *Fix:* Use `DummyVecEnv` with `n_envs = 16` stratified across historical regime blocks (`n_steps = 128` or `256` per env $\implies$ `2,048–4,096` diverse transitions per rollout spanning all market years simultaneously).
2. **Prevent PPO/SAC Late-Training Collapse (The `10k -> 100k` Deterioration Problem):**
   * Lower PPO `n_epochs` from `10` to **`3` or `4`** and add `target_kl = 0.015`.
   * Raise PPO `ent_coef` from `0.0` (`rl/ppo/config.py:3`) to **`0.005–0.01`** so Gaussian std doesn't prematurely collapse onto deterministic corner actions.
   * Lower discount factor $\gamma$ from `0.99` (`100`-session effective horizon) to **`0.90–0.94`** (`10–17` session swing horizon). In `gae-variance-2026-10-25`, $\gamma = 0.99$ inflated critic target variance >4× because daily market shocks 80 days later are pure noise relative to today's swing trade!
   * Apply **`LayerNorm` + `SiLU`/`Tanh` + `AdamW(weight_decay=1e-3)` + Polyak/EMA Actor Weight Averaging (`tau_actor = 0.005`)**: Evaluating an Exponential Moving Average of actor weights eliminates the noisy last-step regression (`selected 32.3%` vs `final 30.0%` or `12.9%`).
3. **Eliminate In-Validation Checkpoint Cherry-Picking; Use Expanding Annual Walk-Forward Fits:**
   * Notice why `Separated Ridge` transferred well to 85 unseen stocks while RL models trained once on `2010–2020` degraded on `2021–2023`: financial dynamics drift across multi-year macro cycles, and picking `best.zip` out of 10 checkpoints *using `2021–2023` validation returns* (`runner.py:42-73`) leaks validation noise into checkpoint selection.
   * Instead, select training steps/regularization solely on **Purged Walk-Forward Folds (`2016, 2017, 2018, 2019, 2020`)**, use **EMA final weights** (no post-hoc checkpoint peaking), and **roll/fine-tune the policy annually** (`train <= year Y-1`, purge 20 sessions, trade `year Y`).

### 6.4 High-Efficiency Complement: Differentiable Portfolio Policy Optimization (DPO)
In robotics (MuJoCo/Atari), environment transitions $s_{t+1} = f(s_t, a_t)$ are unknown black boxes, forcing high-variance Bellman critic bootstrapping (`SAC`/`PPO`) or score-function policy gradients (`REINFORCE`). **In portfolio allocation, historical market returns $r_{t+1}$ and transaction costs $c \|\Delta w_t\|_1$ are known, piecewise-smooth, 100% differentiable functions of the policy's portfolio weights $w_\theta(s_t)$!**

* Add a **`DifferentiablePolicy` (`src/rl_stocks/rl/dpo/`)** using the **exact same neural network architecture** $\pi_\theta(s_t) \to w_t$ and **exact same causal `PortfolioSimulator` cost equations**:
  * Roll out 64–126 session contiguous trajectory batches and backpropagate **exact analytical gradients** directly through net portfolio returns, transaction costs, rebalance deadband (via straight-through estimator), and batch Sortino / Calmar / Active-Return loss!
  * **Why test DPO alongside Residual PPO/SAC?**
    1. Zero critic approximation error ($Q_\phi$ overestimation/underestimation vanishes completely).
    2. **50–100× faster training on CPU** (converges in ~200–500 batch updates in <15 seconds locally vs. 100,000 single-step RL transitions).
    3. Can also **warm-start** the PPO/SAC actor weights before RL fine-tuning on non-differentiable execution rules!

---

## 7. Pillar 5: Two-Stage Sector-to-Stock Hierarchy (Scaling to 111–132+ Stocks)

Once the **Stage 1 Multi-Sector + Defensive ETF Allocator** beats Buy-and-Hold (`SPY` and equal-weight ETF basket) with lower max drawdown and lower volatility, layer individual stock alpha cleanly **without** exploding the RL action space to $132 \times 4 = 528$ continuous dimensions:

1. **Stage 1 (Macro & Sector RL Allocator):** Outputs daily target portfolio weights across the **11 Sector sleeves + Defensive sleeves (`SHY`, `IEF`, `GLD`) + Broad Market (`SPY`/`QQQ`)**, capped by the portfolio volatility targeter.
2. **Stage 2 (Within-Sector Cross-Sectional Alpha Ranker):**
   * Within each equity sector $s$ that receives weight $W_{s,t} > 0$, rank that sector's eligible stocks using an **Ensemble Cross-Sectional Alpha Model** combining:
     * Your proven **Separated Ridge Overnight/Intraday Net-Payoff Forecast** (`models/carry.py`), enhanced with
     * **Idiosyncratic Residual Momentum (`20–60d`) + 5d Residual Reversal + Yang-Zhang Vol Scaling**.
   * Allocate $W_{s,t}$ across either:
     * **Core-Satellite Split:** `50%` in the liquid sector ETF (`XLK`) + `50%` inverse-vol weighted across the top 2–3 highest-scoring stocks in that sector (only tilting into individual stocks when their out-of-fold alpha confidence clears the transaction-cost hurdle!).
   * **Why this beats both pure ETFs and pure 1-stock accounts:** You get low-drawdown macro/sector protection during crashes, zero forced exposure to weak sectors (like Energy in 2018–2019 or Tech/REITs in 2022), and high-conviction stock-picking upside (like `MSFT`, `DE`, `CAT` in `sector-diagnostics-2026-12-29`) with 1/3rd the turnover and drawdown!

---

## 8. Pillar 6: Structural Changes — Repository, Data Layout, and Module Architecture

An audit of the repository footprint reveals **`96,757` lines of Python across `1,219` `.py` files**:
* `src/rl_stocks/`: **579 files** (`training/`: 176, `runtime/`: 78, `evaluation/`: 77, `data/`: 70, `reporting/`: 47, `features/`: 34, `inference/`: 29, `rl/`: 29)
* `scripts/`: **249 standalone scripts** (`build_*_jobs.py` × 32, `report_*.py` × 29, `audit_*.py` × 26, `diagnose_*.py` × 25, `accept_*_smokes.py` × 17)
* `tests/`: **391 flat test files** in a single directory
* `configs/`: **196 files** (including tracked `.npz` weight binaries inside `configs/initializations/`)

Because every preregistered experiment added bespoke modules directly into core packages (`vix_*`, `treasury_*`, `crossq_*`, `gae_*`, `task_*`, `distributional_*`, `recurrent_*`), **domain boundaries have inverted**: `training/runner.py` imports 20+ historical study modules, `runtime/colab/jobs.py` branches across 51 hardcoded plan versions, and mathematical models like `models/policy_trees.py` import Colab hardware checks (`require_colab_cpu`) from `training/recurrent_sac_learner.py`.

Below are the **six concrete structural changes** recommended to make the codebase modular, 50–100× faster at runtime, and 10× faster to iterate on—while keeping 100% of your causal verification and historical reproducibility intact.

---

### 8.1 Package & Directory Restructuring (Quarantine Legacy Studies, Enforce Clean Layering)

Separate **reusable quantitative platform code** (~45 cohesive modules) from **frozen historical study records** (`legacy_studies/`), enforcing strict one-way dependency flow (`core -> data -> features -> portfolio -> models/rl -> walk_forward -> runtime/cli`):

```text
rl-stocks/
├── configs/
│   ├── universes/              # Tradable/context asset definitions (etf_core_18.json, stocks_132.json)
│   ├── feature_sets/           # Composable feature-pipeline definitions (no binary .npz blobs!)
│   ├── policies/               # Algorithm + network + reward configs (residual_ppo, dpo, ridge)
│   ├── manifests/              # Unified declarative ExperimentManifest JSONs
│   └── archive_2026/           # Closed historical experiment JSONs & legacy .npz initializers
├── src/rl_stocks/
│   ├── core/                   # Pure schemas, XNYS calendar math, hashing, provenance (zero ML/Colab imports)
│   ├── data/
│   │   ├── providers/          # Yahoo, Alpaca, Treasury, SEC adapters (strict BarProvider protocol)
│   │   ├── panel_store.py      # Content-addressed Parquet + mmap float32 (T, N, F) PanelDataset v2
│   │   └── validation/         # Point-in-time availability, corporate-action & calendar validators
│   ├── features/
│   │   ├── blocks/             # Modular blocks: price_vol.py, overnight.py, sectors.py, macro_vrp.py, breadth.py
│   │   ├── normalizers.py      # CrossSectionalRankNormalizer & RollingCausalZNormalizer
│   │   └── pipeline.py         # 3-stage DAG builder: PerAsset -> MacroAsOf -> CrossSectional -> Normalize
│   ├── portfolio/              # Replaces tightly coupled single-ticker environment/ + risk/
│   │   ├── kernel.py           # Vectorized (N,) accounting, rebalance deadband, fees/impact, cash T-bill yield
│   │   ├── projection.py       # Simplex projection, ex-ante Yang-Zhang vol targeter, residual anchor w_base
│   │   ├── rewards.py          # ActiveSortinoShield, DifferentialSortino, NetLogEquity
│   │   └── gym_env.py          # Multi-asset PortfolioTradingEnv + vectorized regime-stratified sampler
│   ├── models/                 # Pure mathematical/ML models (ZERO runtime/Colab imports!)
│   │   ├── encoders.py         # Permutation-equivariant SharedAssetEncoder + CrossAssetAttention
│   │   ├── linear_alpha.py     # Separated Ridge / ElasticNet cross-sectional forecasters
│   │   ├── dpo.py              # Differentiable Portfolio Policy Optimization (autograd over PortfolioKernel)
│   │   └── rl_factory.py       # Residual PPO / SAC / Recurrent wrappers + EMA/Polyak actor wrapper
│   ├── evaluation/
│   │   ├── walk_forward.py     # Purged expanding-annual walk-forward engine & multi-seed aggregator
│   │   ├── gates.py            # Institutional gates (excess return, MDD <= 0.7*Hold, Sharpe, best-month drop)
│   │   └── attribution.py      # Unified sector, overnight/intraday, cost, and drawdown-window attribution
│   ├── inference/
│   │   ├── bundle_v2.py        # Immutable frozen multi-asset bundle (weights + normalizer + feature DAG hash)
│   │   └── shadow/             # Live forward-observation journal & future Alpaca paper adapter
│   ├── runtime/
│   │   ├── backend.py          # ComputeBackend protocol: LocalVectorBackend vs. ColabMeteredBackend
│   │   ├── colab/              # Metered session lifecycle, watchdog, ledger, artifact transport ONLY
│   │   └── cli.py              # Single unified `rl-stocks` CLI entry point (replaces 249 scripts/*.py)
│   └── legacy_studies/         # Quarantined v2..v51 study modules (keeps old artifacts verifiable, zero core coupling)
└── tests/
    ├── unit/                   # Fast (<3s) causality, split/dividend, portfolio kernel, & normalizer invariants
    ├── integration/            # Walk-forward pipeline, save/load parity, & local-vs-remote determinism
    └── legacy_studies/         # Frozen historical study tests (excluded from default `pytest -m "not legacy"`)
```

---

### 8.2 Data Storage Structure: Replace Monolithic `dataset.json` with Columnar `Parquet` + Memory-Mapped `3D Panel Tensors`

Even though `pyarrow==21.0.0` is **already installed in `pyproject.toml`**, `src/rl_stocks/data/generation/datasets.py` currently serializes every dataset into a single gigantic text file (`data/datasets/<sha256>/dataset.json`) storing per-symbol lists of `asdict(Bar)` string dictionaries:
* On every episode reset (`TradingEnv.reset`, `env.py:52`), Python reconstructs thousands of `[Bar(**b) for b in self.episode["bars"]]` objects.
* On every environment step (`Simulator.advance`, `simulator.py:62`), Python re-parses ISO timestamp strings (`timestamp(previous.available_time)`) and normalizes features via Python list comprehensions (`[(v-m)/s for ...]`).
* Worse, storing data as **isolated per-symbol episode dicts** (`"AAPL-train-0"`) makes cross-sectional operations (sector dispersion, cross-stock ranking, covariance estimation $\hat{\Sigma}_t$, and multi-asset rebalancing) structurally painful—which is why 10+ separate `*_data.py` and `*_payload.py` scripts had to rebuild custom tables from scratch.

**Structural Fix — `PanelDataset v2` Directory Contract:**
Store each content-addressed dataset `data/panels/<manifest_sha256>/` as:
1. `manifest.json` (~4 KB): universe, XNYS `sessions[T]`, `symbols[N]`, `feature_names[F]`, split & 20-day purge boundaries, provenance audit, and **exact SHA-256 digests of every binary array file**.
2. `bars.parquet`: Zstd-compressed PyArrow table of raw OHLCV + splits + dividends + `available_time_ns` (`int64` UTC nanoseconds) for fast auditing and ad-hoc inspection.
3. Contiguous memory-mapped arrays (`mmap_mode="r"`):
   * `prices.npy` — `float64[T, N, 6]` (`open, high, low, close, dividend, split`)
   * `features.npy` — `float32[T, N, F]` (causally normalized feature tensor)
   * `masks.npy` — `bool[T, N, 3]` (`bar_valid`, `feature_ready`, `tradable_in_universe`)
   * `cash_rate.npy` — `float64[T]` (causal daily risk-free T-bill accrual rate)

**Impact:** Zero JSON parsing overhead, zero object allocation on `reset()`, zero ISO string parsing during `step()`, and **16 parallel `DummyVecEnv` workers share the exact same read-only `mmap` pages in OS page cache with near-zero RAM usage**.

---

### 8.3 Unify the Forked Feature Builders into a 3-Stage Composable `FeaturePipeline` DAG

Currently, `features/registry/assemble.py` only handles single-symbol price lists for the original 7 indicators plus `weekly`, `supply_demand`, `trend_context`, and `session_mode`. Because `assemble(bars)` takes **one symbol at a time**, every cross-asset or macro feature (`volatility_payload.py`, `treasury_payload.py`, `carry_data.py`, `breadth_data.py`, `sector_leads_data.py`, `swing_data.py`, `momentum_data.py`) had to **fork dataset generation** into an incompatible payload format—preventing you from combining your best signals!

**Structural Fix — Standardized 3-Stage Panel Feature Pipeline (`features/pipeline.py`):**
Every feature family implements a uniform `FeatureBlock` interface operating on aligned `(T, N)` panel arrays with strict prefix-invariance tests (`f(panel[:t]) == f(panel)[:t]`):
1. **Stage A — `PerAssetTimeSeriesBlock` `(T, N) -> (T, N, F_a)`:** Vectorized per-symbol causal indicators (Yang-Zhang vol, overnight/intraday returns, vol-scaled momentum, efficiency ratio, volume asymmetry).
2. **Stage B — `MacroAsOfBlock` `(T,) -> (T, F_m)`:** Calendar-verified `int64` nanosecond backward `asof` joins for VIX/VRP, MOVE, and Treasury yield changes (computed once per date $t$, broadcast cleanly without duplicating 55 columns in raw storage).
3. **Stage C — `CrossSectionalPanelBlock` `(T, N, F_a) -> (T, N, F_c)`:** Across `masks.tradable[t]` on date $t$ only, computes Causal Rolling Sector Affinity ($\hat{\beta}_{i,s,t}, \epsilon_{i,t}$), the 6 Sector-Regime Composites, Universe Breadth, and **Cross-Sectional Percentile Ranks**.

Adding or ablating any indicator block becomes a **1-line list edit in `ExperimentManifest.feature_blocks`**—eliminating all bespoke `*_payload.py` files permanently.

---

### 8.4 Extract a Pure Vectorized `PortfolioKernel` Shared Across RL, DPO, Walk-Forward, and Shadow Inference

Right now, accounting and action rules are split across `Portfolio` (single-stock `int` shares), `Simulator` (20-day forced exit + target-zone intraday checks), `decisions.py` (`target-zone-v1` 4-tuple), and bespoke supervised replay loops (`carry_data.py`, `directional_choice.py`, `policy_trees.py`).

**Structural Fix:** Build one pure, stateless/struct-state **`PortfolioKernel` (`portfolio/kernel.py`)** implemented in vector operations supporting both **NumPy** (`float64` exact reference mode) and **PyTorch** (differentiable autograd mode):
* Input at step $t$: `(state_t, target_weights_t, prices_t, prices_t_plus_1, config)`
* Applies in exact causal order:
  1. Split & cash-dividend adjustments at $t+1$ open.
  2. Ex-ante Yang-Zhang portfolio volatility cap ($\hat{\sigma}_{p,t} \le \sigma_{\max}$) and residual anchor blending ($w_{\text{base},t} + \kappa \Delta w_t$).
  3. No-trade rebalance deadband ($|w_{i,t}^{\text{target}} - w_{i,t}^{\text{drifted}}| > \delta$).
  4. Adverse open fill impact + fee deduction + daily T-bill yield on free cash sleeve.
  5. Close-to-close equity mark, drawdown state update, and `ActiveSortinoShield` reward calculation.
* **Why this structural seam is transformative:** `PortfolioGymEnv` (PPO/SAC), `DifferentiablePortfolioPolicy` (DPO), `LinearAlphaEvaluator` (Separated Ridge), and `ShadowAccountJournal` all call **the exact same 120-line `PortfolioKernel`**—guaranteeing byte-identical cost/fill accounting across every model family!

---

### 8.5 Invert the Colab Coupling & Consolidate 249 `scripts/*.py` into One CLI

1. **Remove Runtime Guards from Domain/Model Code:**
   * Delete `require_colab_cpu()` from `models/policy_trees.py` and `training/` learners. Models and trainers must be 100% hardware- and platform-agnostic so unit tests, synthetic sanity checks, and sub-second local walk-forward screens run anywhere without mocking `RL_COLAB_OWNED_WORKER`.
   * Move session metering, budget ledger enforcement, and remote artifact upload/download strictly into `runtime/colab/backend.py` implementing a clean `ComputeBackend.submit(manifest)` interface.
2. **Replace 249 Ad-Hoc `scripts/*.py` Files with Unified `rl-stocks` Subcommands:**
   * `pyproject.toml` already defines `rl-stocks = "rl_stocks.runtime.local:main"`. Expand it into 6 declarative subcommands:
     * `rl-stocks ingest --universe configs/universes/etf_core_18.json`
     * `rl-stocks build-panel --snapshot <sha> --features configs/feature_sets/sector_vrp_v2.json`
     * `rl-stocks backtest --manifest configs/manifests/vol_managed_baseline.json --backend local`
     * `rl-stocks train --manifest configs/manifests/residual_ppo_sectors.json --backend local|colab`
     * `rl-stocks diagnose --run <artifact_dir>` (generates unified HTML/JSON sector, regime, monthly-concentration, and cost attribution)
     * `rl-stocks shadow --bundle <bundle_sha> --collect`
3. **Replace Binary `.npz` Initializer Files in Git with Deterministic Seeded Factories:**
   * Currently `configs/initializations/` commits binary `.npz` weight snapshots to Git for cross-arm parity, requiring custom `build_*_initializations.py` scripts whenever input dimensions change by 1 column.
   * Instead, use a deterministic `torch.Generator("cpu").manual_seed(seed)` layer-by-layer orthogonal initializer keyed by *layer name* (so shared layers receive identical weights even when an ablation arm masks or adds feature columns), asserting compact SHA-256 weight digests in metadata without storing binary blobs in Git.

---

### 8.6 Restructure Tests and Artifact Retention

* **Tiered Pytest Execution (`pyproject.toml` markers):**
  * `pytest tests/unit` (**target < 3 seconds**): prefix-causality fuzzing (altering `bars[t+1:]` never changes `features[:t+1]` or `weights[:t+1]`), accounting conservation identities, normalizer stationarity, and action simplex bounds.
  * `pytest tests/integration` (**target < 15 seconds**): end-to-end tiny synthetic walk-forward run across Ridge, DPO, and Residual PPO/SAC + bundle freeze/restore parity.
  * `pytest -m legacy tests/legacy_studies`: runs the ~300 historical study contract tests only in CI or when modifying `legacy_studies/`.
* **Unified Study Registry (`results/registry.jsonl`):**
  * Alongside human-readable `results/latest.md`, append one machine-readable JSONL summary row per completed manifest (`manifest_sha`, `dataset_sha`, `git_sha`, `seed_metrics`, `mdd`, `sharpe`, `sortino`, `best_month_excluded_excess`, `passed_gates`) so cross-study meta-analysis and leaderboard generation are automatic.

---

## 9. Streamlining the Scientific Loop & Acceptance Gates

Preserve every bit of scientific integrity in `AGENTS.md` and `docs/research-loop.md` (preregistered JSON protocols, SHA-256 dataset verification, multi-seed checks, retired `2024+` test isolation, Colab ledger tracking), while pairing the structural refactor above with stricter low-risk gates:

1. **Single Declarative `ExperimentManifest` Schema (Replaces `jobs.py` Versions 2–51):**
   ```json
   {
     "protocol_version": "unified-v1",
     "hypothesis": "Residual PPO over VolManagedSectorParity improves Sortino and beats SPY with <70% MDD",
     "panel_sha256": "...",
     "feature_blocks": ["ohlcv_yang_zhang", "overnight_intraday_atr", "sector_regimes_6", "vrp_move_rates", "breadth_corr"],
     "normalizer": "cross_sectional_rank_plus_rolling252",
     "portfolio": {"vol_target": 0.12, "vol_cap": 0.15, "rebalance_band": 0.025, "max_sector_weight": 0.25, "cash_sleeve": "SHY"},
     "algorithm": {"kind": "residual_ppo", "encoder": "shared_set_attention_32", "gamma": 0.92, "n_envs": 16, "n_epochs": 4, "ent_coef": 0.008, "ema_tau": 0.005},
     "reward": {"kind": "active_sortino_shield", "alpha_active": 0.5, "lambda_down": 20.0, "lambda_dd": 5.0},
     "walk_forward": {"expanding_folds": [2017, 2018, 2019, 2020], "development": "2021-2023", "seeds": [11, 23, 37]},
     "gates": {"min_excess_cagr": 0.0, "max_mdd_ratio_vs_hold": 0.75, "min_sharpe_gain": 0.20, "survive_best_month_removal": true}
   }
   ```
2. **Upgrade Acceptance Gates to Institutional Low-Risk Standards:**
   * **Risk Gate 1 (Max Drawdown Compression):** Portfolio Max Drawdown **strictly shallower** than Buy-and-Hold (target: $|\text{MDD}_{\text{Model}}| \le 0.75 \times |\text{MDD}_{\text{Hold}}|$, replacing the old rule that tolerated drawdowns 2 pp *worse* than holding).
   * **Risk Gate 2 (Sharpe, Sortino & Calmar Lift):** Net annualized Sharpe $\ge \text{Sharpe}_{\text{Hold}} + 0.20$ and Calmar Ratio ($\text{CAGR} / |\text{MDD}|$) $\ge 1.3 \times \text{Calmar}_{\text{Hold}}$ across the 3-seed mean and at least 2 of 3 seeds.
   * **Concentration Gate 3 (Best-Month & Best-Sector Robustness):** Positive active return and positive Sharpe gain remain after zeroing out the single strongest calendar month (preventing single-crash overfitting like June 2020 or March 2020).

---

## 10. Concrete Phased Execution Roadmap

Execute these phases in strict order, verifying each structural and quantitative lift against its matched baseline before adding complexity:

### Phase 0: Codebase & Data Structural Refactor (Days 1–3)
- [ ] Quarantine `v2..v51` study-specific modules into `src/rl_stocks/legacy_studies/`, move historical scripts/tests behind `legacy` namespaces, and remove `require_colab_cpu()` from `models/`.
- [ ] Implement `PanelDataset v2` (`Parquet` + memory-mapped `float32/float64 (T, N, F)` arrays + SHA-256 `manifest.json`) and the 3-stage `FeaturePipeline` (`PerAsset -> MacroAsOf -> CrossSectional -> Normalize`).
- [ ] Implement the unified `PortfolioKernel` (NumPy + PyTorch autograd compatible) and single `ExperimentManifest` runner under `rl-stocks` CLI.

### Phase 1: Un-Handicap Execution & Build the Multi-Asset Sector + Defensive ETF Benchmark (Week 1)
- [ ] Ingest & verify daily total-return-capable bars (with cash dividends & splits) for defensive sleeves **`SHY` (or `BIL`), `IEF`, `TLT`, and `GLD`**, alongside the existing **11 Sector ETFs (`XLK..XLU`)** and **4 Broad ETFs (`SPY, QQQ, IWM, DIA`)**.
- [ ] Wire `PortfolioTradingEnv` on top of `PortfolioKernel`:
  - Remove the forced 20-session `holding_limit` liquidation and mandatory `near`/`far` upside caps.
  - Enable `rebalance_band = 0.025` (`2.5%` weight deadband) and risk-free cash carry (`SHY` sleeve / T-bill rate).
- [ ] Establish two zero-ML **Causal Structural Baselines** on `2017–2020` (walk-forward) and `2021–2023`:
  1. `EqualWeightBuyHold` & `SPYBuyHold` (under identical cost assumptions).
  2. `VolManagedSectorParity` (`12%` target Yang-Zhang portfolio vol + `SHY` cash sweep + `2.5%` rebalance deadband).
  * *Why first:* Measure exact Sharpe and drawdown gains from removing the 13.17 pp simulator drag + adding multi-sector vol targeting before fitting a single neural parameter.

### Phase 2: Stationary Normalization & High-Signal Sector/Macro Indicator Pack (Week 1–2)
- [ ] Implement `CrossSectionalAndRollingNormalizer` (cross-sectional rank `[-1, 1]` per session for asset features + trailing 252-day causal z-score for macro series; zero static 2010–2020 level leakage).
- [ ] Implement the 6 modular `FeatureBlock` modules:
  1. ATR-normalized Overnight vs. Intraday Tug-of-War (`5d, 20d, 60d`).
  2. Yang-Zhang OHLC Volatility, Vol Term Structure ($\sigma_5/\sigma_{20}, \sigma_{20}/\sigma_{60}$), and Downside Semivariance.
  3. Volatility-scaled multi-horizon momentum (`21d, 63d, 126d`) + Kaufman Efficiency Ratio + 5d residual reversal.
  4. 6 Orthogonal Sector-Regime Composites (`Cyclical-Defensive`, `Inflation-Duration`, `RateStress`, `SectorDispersion`, `SectorBreadth`, `CrossSectionalSectorRank`).
  5. Implied-vs-Realized **Variance Risk Premium (`VRP`)**, `MOVE/VIX` stress ratio, and 20d Treasury yield/slope *changes* (rolling z-scored).
  6. Universe Breadth (`% > EMA50/200`, average stock-SPY 20d correlation $\bar{\rho}_{20}$) and Causal Rolling Sector Affinity ($\hat{\beta}_{i,\text{mkt}}, \hat{\beta}_{i,s}, R^2_i, \epsilon_i$).

### Phase 3: Residual Multi-Sector RL Allocator & Differentiable Sortino Policy (Week 2–3)
- [ ] Implement **Shared Permutation-Equivariant Asset Encoder + Cross-Asset Attention** (~6k parameters, `LayerNorm`, `AdamW`, EMA actor weights) outputting **residual portfolio tilts $\Delta w_\theta(s_t)$** around `VolManagedSectorParity` with ex-ante vol cap.
- [ ] Train and compare **three matched expanding-annual walk-forward learners** across seeds `11, 23, 37`:
  1. **Cross-Sectional Penalized Ridge / ElasticNet -> Risk-Parity Tilts** (fast linear benchmark).
  2. **Differentiable Sortino Portfolio Policy (DPO)** (exact analytical gradients through `PortfolioKernel` Active-Sortino-Shield objective).
  3. **Multi-Env Residual PPO & Residual SAC** (`n_envs=16`, $\gamma=0.92$, `ent_coef=0.008`, `n_epochs=4`, EMA actor weights, `active_sortino_shield` reward).
- [ ] Gate strictly on multi-seed walk-forward + `2021–2023` development: positive net excess return, Sharpe lift $\ge +0.20$, $|\text{MDD}| \le 0.75 \times |\text{MDD}_{\text{Hold}}|$, and positive excess after removing the strongest month.

### Phase 4: Two-Stage Hierarchical Stock Overlay & Prospective Shadow Campaign (Week 4+)
- [ ] Add Stage 2 within-sector stock selection across the audited 107/132-stock panel using Causal Rolling Sector Affinity + Separated Overnight/Intraday + Idiosyncratic Momentum/Reversal scores (Core Sector ETF + Top-K Satellite Stocks).
- [ ] Freeze the winning multi-seed ensemble bundle (`bundle_v2.py`) with SHA-256 checksums and launch the **126-session prospective forward shadow campaign** (`src/rl_stocks/inference/shadow/`) before enabling any Alpaca paper-order adapter.

---

## 11. Independent review · December 30, 2026

This section is a second reading of the same repository. Sections 1–10 stay as written. The research goal remains: a learned model that beats matched buy-and-hold of the **same stocks and ETFs** after costs, with **drawdown no worse than holding**, using **indicators and sector data as inputs**. Supervised models stay required comparators. Indicators remain features. Fixed rules stay diagnostic. A candidate still needs chronological, multi-seed, and prospective evidence.

[results/latest.md](results/latest.md) still records that **no model has passed multi-seed and prospective confirmation**. Causal timestamps, train-only fits, purge, immutable manifests, failed-result retention, retired-test isolation, and Colab metering should stay intact.

### 11.1 What the audit gets right

The current research route has produced many controlled negatives and no qualifying winner. Several structural facts in sections 1–5 match the code and dated results:

- Training still steps one `TradingEnv` at a time. [src/rl_stocks/training/runner.py](src/rl_stocks/training/runner.py) builds a single environment; [src/rl_stocks/environment/trading/env.py](src/rl_stocks/environment/trading/env.py) uses a four-component continuous action for that one account.
- In [configs/universes/sector_research.json](configs/universes/sector_research.json), 22 stocks and four broad ETFs are tradable. The 11 sector SPDRs are `role: context`. A single-name book cannot rotate capital across sectors, Treasuries, or gold.
- [src/rl_stocks/environment/execution/simulator.py](src/rl_stocks/environment/execution/simulator.py) forces a close when `age >= max_holding` with `max_holding=20`. On the 85 additional stocks, separated ridge finished **37.22** sessions flat, with **30.68** holding-limit exits and only **7.63** requested direction changes ([results/sector-diagnostics-2026-12-29/README.md](results/sector-diagnostics-2026-12-29/README.md)).
- On the fitted 2018–2020 window, a fixed always-long simulator request earned **43.28%** versus matched holding **56.45%** ([results/feasible-references-2026-10-31/README.md](results/feasible-references-2026-10-31/README.md)).
- Default reward is unpenalized net log equity ([src/rl_stocks/environment/rewards/equity.py](src/rl_stocks/environment/rewards/equity.py)). Development gates also require drawdown. Separated ridge with long or short requests returned **70.09%** versus holding **56.45%** on the original panel and still failed the 2-point drawdown limit in all three seeds ([results/directional-choice-2026-12-27/README.md](results/directional-choice-2026-12-27/README.md)).
- RL studies repeatedly peak early and fade: SAC selected **32.31%** at 10k versus **30.01%** at 100k, against holding **30.60%** on reused 2021–2023 development history ([results/latest.md](results/latest.md)).
- [src/rl_stocks/data/generation/datasets.py](src/rl_stocks/data/generation/datasets.py) fits one static mean and scale on training rows. That is correct for leakage control and still leaves later regimes far from the training distribution.
- Combined sector rotation emits 55 channels (11 sectors × ready/return/relative/rank fields) and, when classifications are off, those channels are identical across stocks on a given date ([src/rl_stocks/features/sectors/rotation.py](src/rl_stocks/features/sectors/rotation.py)). The December 30 sector-lead study found **0.82%** higher squared error from other sectors ([results/sector-leads-2026-12-30/README.md](results/sector-leads-2026-12-30/README.md)).
- The strongest recent local signal is overnight versus intraday separation. That lead is concentrated: removing June 2020 left **2.65** points of the additional-stock lead and turned the original-panel lead into a **1.51**-point deficit ([results/monthly-excess-2026-12-28/README.md](results/monthly-excess-2026-12-28/README.md), [results/sector-diagnostics-2026-12-29/README.md](results/sector-diagnostics-2026-12-29/README.md)).
- PPO defaults are `n_epochs=10`, `ent_coef=0` ([src/rl_stocks/rl/ppo/config.py](src/rl_stocks/rl/ppo/config.py)); the factory sets `gamma=.99` ([src/rl_stocks/rl/registry/factory.py](src/rl_stocks/rl/registry/factory.py)); remote non-smoke PPO overrides `n_steps=1000`, `batch_size=50` ([scripts/remote_train.py](scripts/remote_train.py)).
- [src/rl_stocks/runtime/colab/jobs.py](src/rl_stocks/runtime/colab/jobs.py) still dispatches about **50** plan-version branches. `src/rl_stocks/training/` has **176** Python files and `scripts/` has **247**. The study-wrapper cost is real.

Keep the causal discipline. Treat the formulation and execution questions as first-class research, ahead of another optimizer tweak on the same single-name MDP.

### 11.2 Qualifications

Several claims in sections 1–10 are useful hypotheses and still need measurement inside this repository.

**The 13.17-point figure is a fitted-window diagnostic.** `56.45 − 43.28 = 13.17` describes one always-long path with active 5 ATR stops, 8 ATR near targets, 4 ATR width, whole shares, costs, and the 20-session limit. The same feasible-reference note records SAC final stocks at **62.78%** and GRU final ETFs at **61.28%**, each above that long reference in one group. Holding-limit churn is a real participation cost. It does not set a hard ceiling on every learned policy.

**Volatility-managed drawdown cuts of 30–50% are literature, not a local result.** Moreira and Muir motivate a diagnostic. This repo has not yet run a matched vol-managed baseline on the same symbols, dates, costs, and holding comparison. Until that path exists, residual RL around a 12% target is an untested design.

**A vol-parity overlay is a fixed trading rule.** It can be a benchmark beside cash and buy-and-hold. The learned model still has to choose exposure from features. Residual tilts around a disclosed overlay can be studied later; the overlay’s return and drawdown must be reported separately from the learned increment.

**Differentiable portfolio optimization needs a simpler kernel.** Historical weights, next returns, and linear costs can be differentiated. The current simulator also uses whole shares, gap geometry checks, stop/target races, and forced holding-limit exits. Those maps are discontinuous. A bounded DPO test belongs on a declared weight-and-cost kernel with an accounting identity against the NumPy path. It does not silently replace [simulator.py](src/rl_stocks/environment/execution/simulator.py).

**A 2.5% rebalance deadband is a small cost item.** The October 20 participation diagnosis found small same-side resizes costing **0.05–0.12** percentage points and concluded that fill count overstates the savings opportunity ([results/participation-diagnostic-2026-10-20/README.md](results/participation-diagnostic-2026-10-20/README.md)). Holding-limit exits, participation, and signal error remain the larger measured gaps.

**Shorts stay in the objective.** [docs/short-side.md](docs/short-side.md) requires separate long/short P&L and joint positive-return reporting on declining stocks. Rotating into `SHY`, `IEF`, or `GLD` is a different universe study. It can be declared later. It does not retire the short-side question, and future decline labels remain reporting-only.

**Changing the tradable set changes the claim.** Beating SPY with a sector-plus-defensive ETF book is a different result from beating holding of the same stocks and ETFs. Any new universe needs its own matched holding benchmark, costs, and gates.

**Low risk and maximum gain pull against each other.** Volatility targeting usually reduces crash drawdown and also reduces bull-market compounding. Before a new protocol, freeze whether success means higher net return with drawdown no worse than holding, or higher Sharpe/Calmar with comparable return. The current development targets already require stock and ETF excess and a 2-point drawdown allowance ([docs/research-loop.md](docs/research-loop.md#development-targets)). Tightening those gates is a protocol change and must be declared before fitting.

**A full rewrite is later engineering.** Quarantining studies, Parquet panels, and a single CLI may reduce iteration cost. Frozen reproduction of closed studies still has to work. The current loop asks for one hypothesis, one protocol, and a recorded failure or pass. Source under `src/rl_stocks/` is **572** Python files and **46,438** lines; the qualitative wrapper problem stands even where section 8’s inventory counts differ.

**The current frozen 22-stock transfer stays first.** [docs/model-roadmap.md](docs/model-roadmap.md) already asks to check the six frozen models on the additional November histories. That diagnostic uses saved weights and does not reopen fitting.

### 11.3 Recommended sequence

Work one declared hypothesis at a time. Keep 2021–2023 exploratory. Keep retired 2024+ closed. Any qualifier still needs a frozen prospective shadow period.

1. **Finish the frozen 22-stock transfer.** No fitting, no threshold change, no model reselection. Report full-history names separately from the two shorter listings.
2. **Measure the execution gap on reused development dates.** Replay always-long under the current simulator against matched holding. Then replay declared diagnostic variants of the holding limit and target zones. These paths characterize friction. They do not become a new learned model, and they do not mutate the frozen simulator used by closed studies.
3. **Add one input family at a time**, each to a matched supervised/ridge control and a matched RL arm, with indicators as features only:
   - Overnight versus intraday fields first. Separated ridge is the strongest recent local result, and optional session fields already exist in [src/rl_stocks/features/price/sessions.py](src/rl_stocks/features/price/sessions.py). Default RL observations still use the original seven daily indicators unless a study opts in.
   - Compact sector-regime composites next: cyclical-versus-defensive, inflation-versus-duration, sector dispersion, and sector breadth. Keep the 55 raw sector columns out of the next dense MLP.
   - Causal rolling stock-to-sector loadings after that, so a stock observation can see its own sector affinity without backdated Yahoo labels. Optional relationship fields in [src/rl_stocks/features/market/relationships.py](src/rl_stocks/features/market/relationships.py) remain disabled until a separate admission.
4. **Version a new environment only if always-long still cannot match holding** after the execution measurement. A multi-asset book is justified by that evidence. Keep the current single-name simulator frozen for historical reproduction.
5. **Test a risk-aware reward as its own study**, after feature and execution questions are separated. Report net return, drawdown, volatility, turnover, and costs. Keep any vol-managed path as a benchmark.
6. **Confirm only a frozen qualifier** on new prospective dates. Repeated development history cannot establish live behavior.

Cross-sectional ranks and rolling 252-session macro z-scores are reasonable later normalization studies. They need a panel or a declared rolling fit, train-only within each fold, and a matched control. Static train-only z-scores remain the frozen contract for existing bundles.

Annual walk-forward refits already help the supervised ridge path. RL studies that train once on 2010–2020 and then select among 2021–2023 checkpoints are more exposed to regime drift. A later RL protocol can declare expanding annual fits and EMA or final weights, with selection confined to training-era folds.

### 11.4 What to leave closed for now

- Another optimizer, entropy, or discount tweak on the same four-component single-name MDP, without a new execution or input diagnosis.
- Stacking EMA/SMI, SwingTrend, VIX, Treasury, sector-lead, or policy-tree families that already failed their gates.
- Presenting volatility targeting, sector parity, or a deadband as learned alpha.
- Dropping shorts or switching the tradable universe in order to make the original same-name holding comparison easier.
- Rewriting storage, CLI, and study layout before the execution-gap measurement.
- Using future declining-stock labels, retired-test bars, or June 2020 concentration as a selection rule.

The useful next research question is narrower than a four-week architecture program: **can a learned policy, given causal indicators and sector context, keep enough of the holding path’s participation to beat matched buy-and-hold after costs, without a worse drawdown, on dates that were not used to choose the model?** Measure the execution gap, then add one input family, then decide whether the environment itself has to change.
