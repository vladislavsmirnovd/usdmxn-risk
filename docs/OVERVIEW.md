# Project overview: how it works and everything it found

This is the long version: what the project does, how the pipeline is built, what every stage computes and every result, with the charts. Short version: [README](../README.md). Risk note: [report/report.md](../report/report.md). Methods in plain language and interview answers: [NOTES.md](../NOTES.md). Rules: [CONSTITUTION.md](../CONSTITUTION.md). Build log: [HISTORY.md](../HISTORY.md). Interactive dashboard: [section 8](#8-interactive-dashboard).

![headline](../report/figures/headline.png)

## 1. The question

A bank holding Mexican pesos cares about two things: *where* USD/MXN goes tomorrow, and *how far* it can go. The project tests both on 17 years of daily data:

- **Part A — direction.** Can a model predict the sign of tomorrow's move well enough to make money after costs and carry? The project tests this honestly: walk-forward, fair nulls, multiple-testing correction.
- **Part B — size of the move.** Can we forecast tomorrow's volatility, turn it into a 99% Value-at-Risk and Expected Shortfall that pass regulatory-style backtests, and use it to size positions and set a limit?

**Answer:** direction is noise; volatility is forecastable and gives VaR models that pass.

## 2. Pipeline

```mermaid
flowchart TD
    subgraph SRC["Data sources"]
        BX["Banxico SIE API<br/>FIX SF43718 · TIIE 28d SF43783"]
        FR["FRED CSV<br/>VIX · Fed funds DFF · WTI"]
        YF["yfinance<br/>MXN=X high / low / close"]
    end
    BX --> DL
    FR --> DL
    YF --> DL
    DL["data/download.py<br/>check SIE catalogue · cache raw CSV"] --> DS
    DS["src/dataset.py<br/>FIX calendar · macro lagged 1 business day<br/>ffill ≤ 5 days · carry = (US − MX)/252<br/>→ data/processed/fx.parquet"]

    DS --> A1["A1 · features.py<br/>18 features, target = sign of r(t+1)<br/>look-ahead truncation test"]
    A1 --> A2["A2 · direction.py<br/>naive · logistic · LightGBM<br/>annual walk-forward 2015–2026"]
    A2 --> A3["A3 · backtest.py<br/>positions ±1/0 · costs · carry<br/>random-sign strategies"]
    A3 --> A4["A4 · tests_stats.py<br/>binomial · Diebold–Mariano · block bootstrap<br/>timing null · execution lag · Bonferroni"]

    DS --> B1["B1 · volatility.py<br/>EWMA · GARCH-t · GJR-t · HAR · LightGBM<br/>1000-day window, refit every 20 days"]
    B1 --> B2["B2 · var.py<br/>99% VaR / ES · Student-t · FHS · HS-250<br/>long USD and long MXN"]
    B2 --> B3["B3 · var_backtest.py<br/>Kupiec · Christoffersen · Basel traffic light<br/>stress windows · model choice rule"]
    B3 --> B5["B5 · limits.py<br/>VaR → USD → position limit"]
    B1 --> B4["B4 · vol_target.py<br/>peso carry trade, fixed vs vol-targeted"]

    A4 --> RP
    B3 --> RP
    B4 --> RP
    B5 --> RP
    RP["report.py → report/report.md · figures · tables"]
```

`make all` runs everything above, then `pytest`. A fresh clone finishes in about 1.5 minutes on a laptop CPU, and reruns are byte-identical (seed 42, deterministic LightGBM).

**Stack:** Python 3.11; pandas / numpy / pyarrow for data; `arch` for GARCH and the stationary bootstrap; statsmodels for OLS with HAC errors; scipy for distributions and tests; scikit-learn for logistic regression and metrics; LightGBM for gradient boosting; matplotlib for charts; pytest for tests. Every assumption is in [`config.yaml`](../config.yaml).

## 3. Data and the timing rule

| Series | Source | Used for |
|---|---|---|
| USD/MXN FIX (MXN per USD) | Banxico `SF43718` | returns, the main series |
| TIIE 28d | Banxico `SF43783` | Mexican rate → carry |
| Effective Fed funds | FRED `DFF` | US rate → carry |
| VIX | FRED `VIXCLS` | risk-appetite feature |
| WTI | FRED `DCOILWTICO` | oil feature (optional) |
| MXN=X OHLC | yfinance | Parkinson variance proxy; FIX-vs-market check |

- **Calendar:** 4,263 days with a published FIX, 2010-01-04 → 2026-12-14. Return rₜ = ln(Sₜ/Sₜ₋₁); positive means the peso weakened.
- **Timing:** the FIX is set around 12:00 Mexico City, before US markets close. A US number dated t (VIX close, Fed funds) is not known at the FIX of day t, so every macro series is **lagged one business day**.
- **Gaps:** forward-fill at most 5 business days. WTI has 4 longer gaps; oil is optional, so those days are kept (the feature is set to 0 and the gap is logged). 0 days dropped.
- **Carry:** (US rate − MX rate)/252 per day for long USD. It averaged **−4.9% a year and was negative on 100% of days**: holding USD against MXN always cost money.

Basic facts: annualised volatility 11.4%, skew **+0.73** (peso sell-offs are the fat tail), excess kurtosis 6.8, up-day share 0.479. Lag-1 autocorrelation: r 0.06, r² 0.19, |r| 0.21. Volatility clusters; direction barely does.

## 4. Part A — direction

**Setup.**
- Target: yₜ = 1 if rₜ₊₁ > 0.
- Features (18): return lags 1–5; 5/20/60-day cumulative returns; 20-day realised vol; rate differential and its 20-day change; VIX and its 5-day change; 5-day oil return; day-of-week dummies.
- Models: naive (training base rate), L2 logistic regression, LightGBM (15 leaves, learning rate 0.03, ≤ 300 trees, early stopping on the last 20% of the training window).
- Walk-forward: every 1 January from 2015 to 2026, refit on all earlier data and predict that year (3,004 test days).
- Signal: long USD if p > 0.5 + thr, short if p < 0.5 − thr, else flat. Thresholds 0 / 0.02 / 0.05 → 9 combinations.
- P&L = pos·rₜ₊₁ + pos·carry − cost·|Δpos|, at 3 bp per side (grid 1 / 3 / 5 / 10 bp).

**Classification.** Accuracy 0.515 / 0.519 / 0.525 and AUC 0.508 / 0.524 / 0.527 (naive / logit / LightGBM). LightGBM stops after 10–24 trees each year.

**Backtest at 3 bp.**

| strategy | Sharpe | annual return | max DD | turnover / year |
|---|---|---|---|---|
| logit thr 0.02 | 0.75 | 7.9% | −27% | 119× |
| LightGBM thr 0.02 | 0.31 | 2.8% | −28% | 115× |
| buy & hold long USD | −0.23 | −2.7% | −79% | — |

**Is it an edge?** No. Out of 9 combinations, 0 pass the rule set before the run (bootstrap p, binomial p and DM p all < 0.05/9 = 0.0056):

| test (logit, thr 0.02) | result | meaning |
|---|---|---|
| Diebold–Mariano, log loss vs naive | p = 0.92 | its probabilities are *worse* than a constant |
| binomial vs same-mix baseline (p₀ = 0.508) | p = 0.030 | not significant after Bonferroni |
| binomial vs raw up-day share | p ≈ 0 | a trap: the model is short USD 65% of the time |
| block-bootstrap Sharpe 95% CI | [0.17, 1.36] | wide; with 9 tries, not enough |
| **Sharpe when entering one FIX later** | **0.06** | the "edge" disappears |

**Where the 0.75 came from.**
- P&L decomposition: spot +9.7% a year, carry +1.8%, costs −3.6%.
- FIX returns have lag-1 autocorrelation **0.060** (se 0.018). Market closes from yfinance have **−0.005**.
- A simple sign(rₜ) rule earns Sharpe 0.66 on FIX and 0.02 on market closes.

The model learned a property of the official *fixing* series, not of the market. You cannot trade at a fixing you have already seen, and one fixing later the signal is gone.

![cumulative P&L](../report/figures/a3_cum_pnl.png)

## 5. Part B — volatility, VaR, limits

### B1 · Volatility forecasts
One-day-ahead variance for 3,005 days (2015 → 2026), rolling 1,000-day window, refit every 20 days (151 refits).

| model | what it assumes | QLIKE | DM vs GARCH (p) | MZ slope |
|---|---|---|---|---|
| **GARCH(1,1)-t** | variance reverts to a long-run level; fat-tailed shocks | **1.496** | — | 0.98 |
| GJR-GARCH-t | + peso sell-offs raise variance more | 1.499 | 0.82 (tie) | 0.79 |
| EWMA λ = 0.94 | no long-run level, fixed decay | 1.524 | 0.06 | 0.81 |
| HAR | daily + weekly + monthly components, OLS | 1.540 | < 0.01 | 0.89 |
| LightGBM on log r² | trees on lagged vol + VIX | 1.624 | < 0.01 | 0.43 (failed) |

- GARCH persistence α+β = 0.95: a shock loses half its effect in about 14 days.
- GJR sign check: on r, γ = −0.124 (t = −4.4). The asymmetry runs the "wrong" way for equities but the right way for a currency where bad news is a *positive* return, so the model is fitted on −r (γ = +0.124).
- The ranking is the same with the Parkinson range as proxy.

![vol forecasts](../report/figures/b1_vol_forecasts.png)

### B2–B3 · VaR, ES and backtests
- Exposures: **long USD** (loses when the peso strengthens) and **long MXN** (loses when the peso weakens, the fat tail).
- Methods for each vol model: parametric Student-t, and FHS (σ̂ × empirical quantile of the model's own standardised residuals). HS-250 is the benchmark.
- 11 models × 2 exposures, 30 breaches expected at 99%; Kupiec passes for 21–41.

![results overview](../report/figures/results_overview.png)

| finding | evidence |
|---|---|
| Skew-aware VaR passes on both sides | GARCH-FHS 38 / 31, GJR-FHS 36 / 33, EWMA-FHS 38 / 33 breaches (MXN / USD) |
| Symmetric-t is wrong on both sides | GARCH-t: 41 MXN (borderline) but only 17 USD (too conservative, Kupiec p 0.009) |
| Historical simulation is too slow | HS-250: 55 MXN breaches, red Basel zone in 8% of windows |
| The ML VaR fails | LightGBM-FHS: 57 / 60 breaches, red in 15% of windows |
| **Chosen by the pre-set rule** | **HAR-t**: 39 / 22 breaches, Kupiec p 0.12, CC p 0.08, 76% green / 24% yellow / 0% red, average VaR 1.83% |

Choice rule: pass Kupiec and conditional coverage with no red window on long MXN, preferably on long USD too, then the lowest average VaR. GARCH-FHS is a close second (+3% average VaR).

Stress windows (long MXN breaches): Nov 2016 1/20, Mar 2020 3/21, Jun 2024 2/20 for HAR-t; HS-250 has 3 / 5 / 2.

![VaR breaches](../report/figures/b3_var_breaches.png)

### B4 · Volatility targeting on the peso carry trade
Long MXN against USD, collecting the rate differential. Fixed 1× vs min(10% / σ̂_GARCH, 2×).

| | fixed 1× | vol-targeted |
|---|---|---|
| annual return | 2.7% | 2.6% |
| volatility | 11.9% | 10.0% |
| Sharpe | 0.23 | 0.26 |
| max drawdown | −33.6% | −31.2% |
| March 2020 | **−21.2%** | **−7.6%** |
| worst day | −7.4% | −5.0% |

It works against volatility spikes: the position was cut to 0.23× by April 2020. It does not protect against slow trends: the 2015–2016 drawdown happened at normal volatility.

![vol targeting](../report/figures/b4_vol_target.png)

### B5 · From VaR to a limit
USD 10M long-MXN position under HAR-t: average 99% VaR **USD 183k**, ES USD 235k; 95th-percentile VaR USD 264k; peak USD 742k (April 2020).

- **Rule:** daily 99% VaR ≤ 0.5% of USD 50M capital = USD 250k.
- **Static limit = 250k ÷ 2.64% (95th-percentile VaR) ≈ USD 9.0M.** The budget held on 96% of days; a flat USD 10M would have broken it on 7% of days.
- **Dynamic overlay:** cut to 250k ÷ today's VaR when that is lower (USD 3.4M at the 2020 peak).
- **Stress add-on:** the worst day at USD 9M would have lost USD 664k, 2.7× the budget, so a stress-loss limit should sit next to the VaR limit.

## 6. How correctness is enforced

| test | what it proves |
|---|---|
| truncation test | features computed on data cut at a date equal the full-sample features → no look-ahead |
| `shift(-1)` feature must fail | the truncation test catches a real leak |
| target-shift test | a misaligned target jumps accuracy from ≈0.5 to >0.95 → the target is aligned |
| volatility timing | changing xⱼ never changes a forecast for day j or earlier |
| Kupiec hand example | T = 250, x = 5 → LR = 1.9568, p = 0.162 |
| Christoffersen | detects 10 breaches in a row, accepts 10 spread out |
| Student-t VaR / ES | match numerical integration; ν → ∞ gives 2.326 |
| carry and costs | long USD pays carry when MX rates are higher; a flip pays 2× cost |

## 7. Limitations

- The FIX is a fixing, not a tradable price.
- Costs are flat; spreads widen in stress.
- Carry uses policy and interbank rates, not forward points.
- About 30 expected breaches give Kupiec low power, so several VaR models are statistically indistinguishable.

## 8. Interactive dashboard

`make app` opens a Streamlit + Plotly dashboard ([`app/dashboard.py`](../app/dashboard.py)) at `http://localhost:8501`.

- **No new numbers.** It reads the pipeline outputs and recomputes every metric live with the project's own functions, so the default settings reproduce this document exactly. A smoke test enforces that.
- **Languages.** English and Russian.
- **Period.** The sidebar sets the evaluation period for every tab: the full 2015+ sample, ±3 months around each stress window, or any range of years.

```mermaid
flowchart LR
    P[("data/processed/<br/>pipeline outputs")] --> APP["app/dashboard.py"]
    SRC["src/ functions<br/>positions · binom_tests · bootstrap_sharpe<br/>dm_test · std_t_quantile · kupiec_pof<br/>christoffersen · historical_var"] --> APP
    APP --> T1["A · Direction"]
    APP --> T2["B1 · Volatility"]
    APP --> T3["B2–B3 · VaR"]
    APP --> T4["B4 · Vol targeting"]
    APP --> T5["B5 · Limits"]
    APP --> T6["Metrics explained"]
```

### Overview

Price history with the stress windows, fat-tailed returns against a normal curve, and the headline results.

![overview tab](img/dashboard_overview.png)

### A · Direction: watch the edge disappear

- **Controls:** model, confidence threshold, costs, execution delay, carry on or off.
- **Recomputed:** Sharpe, drawdown, turnover, hit rate, the matched binomial test against the Bonferroni threshold, a block-bootstrap Sharpe interval, the rank among 1,000 random-sign strategies, and the P&L split into spot, carry and costs.
- **Key experiment:** set the delay to one day. The Sharpe falls from 0.75 to 0.06, the same result as the A4 execution-lag test.

![direction tab](img/dashboard_direction.png)

### B1 · Volatility

Any of the five forecasts can be overlaid on realised 20-day volatility. QLIKE, MSE, Mincer–Zarnowitz and Diebold–Mariano against GARCH are recomputed for the selected period. A small chart shows why QLIKE is the right loss: it punishes under-forecasting risk far more than over-forecasting.

![volatility tab](img/dashboard_volatility.png)

### B2–B3 · VaR and backtests

- **Controls:** 11 models, two exposures, and levels from 95% to 99.5%.
  - Parametric-t VaR is recomputed from the stored μ, σ² and ν.
  - HS-250 is recomputed from returns.
  - FHS is shown at 99%, the only level its quantiles were stored at.
- **Results:** breaches on the chart, Kupiec, Christoffersen, conditional coverage and the ES ratio, plus a rolling 250-day Basel traffic light. The zones come from binomial cut-offs, which give Basel's 4 / 9 at 99%. A table compares every model.

![VaR tab](img/dashboard_var.png)

### B4 · Volatility targeting

Change the target volatility, the leverage cap, the costs and the sizing model. Three panels show the result: cumulative P&L, position size, and the strategy's realised volatility against the target line.

![vol targeting tab](img/dashboard_vol_target.png)

### B5 · Limits

Change the capital, the VaR budget and the stress quantile, and the dashboard returns:
- the static limit;
- the dynamic limit over time;
- the share of days the budget is broken;
- the worst day at the limit.

![limits tab](img/dashboard_limits.png)

### Metrics explained

The tab has a Kupiec calculator (accepted breach range for any T and level), a multiple-testing calculator (the chance of a lucky "significant" result, and the Bonferroni threshold) and a glossary of every metric used in the project.

![metrics tab](img/dashboard_metrics.png)

