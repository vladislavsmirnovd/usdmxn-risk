# Project history and results

A chronological record of how the project was built: what was done at each
step, what went wrong, what was decided and why, and the results. For the
methods in plain language see [`NOTES.md`](NOTES.md); for the risk note see
[`report/report.md`](report/report.md); for the rules see
[`CONSTITUTION.md`](CONSTITUTION.md).

---

## 0. Starting point — 14 Dec 2026

**Spec.** "Project 2: USD/MXN volatility, VaR and direction test". Use daily USD/MXN 2010–2026 to show which part of FX risk is predictable: test direction honestly as a trading signal (Part A), then forecast volatility and turn it into 99% VaR, Expected Shortfall and position limits (Part B). Deliverables: a repo that runs with `make all`, a short risk note, a README with the headline result, and NOTES explaining every method.

**Plan.**
0. Scaffold: config, Makefile, layout.
1. Data: download and align.
2. Part A: stages A1–A4.
3. Part B: stages B1–B5.
4. Tests, report, README, NOTES.
5. Fresh-clone check.
6. Publish.

**Environment.** Apple M5 / 16 GB; Python 3.11.18 in a venv via `uv`. Pinned: pandas 3.1, numpy 2.4, arch 9.0, statsmodels 0.15, scikit-learn 1.9, LightGBM 4.7, yfinance 1.8, scipy 1.17. Everything runs on the laptop CPU in about a minute, so Colab was not needed.

---

## 1. Data (Stage 0)

**Catalogue check.** Both Banxico ids were checked against the SIE catalogue before any download:
- `SF43718` = "Pesos por dólar E.U.A. … Fecha de determinación (FIX)", daily ✔
- `SF43783` = "TIIE a 28 días, tasa de interés en por ciento anual", daily ✔

**Downloads.** FIX and TIIE from Banxico (4,304 rows each from Nov 2009). VIX, DFF and WTI from FRED. MXN=X OHLC from yfinance.

**Issue: dropped days.** The first build dropped 4 FIX days. The cause was WTI: FRED's DCOILWTICO has gaps longer than 5 business days (2011-05-10, 2011-05-31, 2011-06-21, 2015-01-30). Oil is an *optional* feature in the spec, and dropping FIX days would break the return series used for VaR.
→ **Decision:** only required series (FIX, VIX, DFF, TIIE) can drop a day. Oil gaps are logged and the oil feature is set to 0 (neutral) there. Result: 0 days dropped, 4,263 FIX days.

**Alignment.** All macro series are lagged one business day, because the FIX is set at noon in Mexico City, before the US close. TIIE is lagged too, to be conservative. Carry per day = (DFF − TIIE)/100/252 for a long-USD position.

**First numbers:**
- FIX went from 12.92 to 19.87 (peak 25.12 on 2020-03-24).
- Annualised volatility 11.4%, skew +0.73, excess kurtosis 6.8.
- Up-day share 0.479.
- Long-USD carry averaged −4.9% a year and was negative on 100% of days.
- Lag-1 autocorrelation: r 0.059, r² 0.194, |r| 0.207. Volatility clustering was visible from the start.
- FIX returns and yfinance close returns correlate only 0.50: the two series sample different times of day.

---

## 2. Part A — direction

### A1 Features and look-ahead checks
- 18 features: return lags 1–5; 5/20/60-day cumulative returns; 20-day realised vol; rate differential and its 20-day change; VIX and its 5-day change; 5-day oil return; day-of-week dummies.
- 4,204 usable rows.
- **Truncation test** (features recomputed on data cut at three dates must match the full-sample ones): pass.
- **Target-shift test:** logit accuracy 0.519 on the real target vs 0.982 with the target shifted one day back. The pipeline would catch a misaligned target.

### A2 Walk-forward models (12 annual refits, 3,004 test days)

| model | accuracy | AUC | log loss | Brier |
|---|---|---|---|---|
| naive | 0.515 | 0.508 | 0.6926 | 0.2497 |
| logit | 0.519 | 0.524 | 0.6977 | 0.2520 |
| LightGBM | 0.525 | 0.527 | 0.6911 | 0.2490 |

LightGBM early-stopped after 10–24 trees every year: there was almost nothing to learn. One minor fix: the deprecated `eval_set` argument was replaced with `eval_X`/`eval_y`.

### A3 Backtest (3 bp/side + carry)
- logit (thr 0.02): Sharpe 0.75, 7.9% a year, max drawdown −27%.
- LightGBM: Sharpe 0.31.
- Buy-and-hold long USD: Sharpe −0.23.
- Logit Sharpe by cost: 0.98 / 0.75 / 0.52 / −0.04 at 1 / 3 / 5 / 10 bp, with turnover of about 120× a year.

### A4 Formal tests, and the investigation they triggered
The first A4 run showed the logit beating 100% of random-sign strategies with a bootstrap 95% CI of [0.17, 1.36]. Per the constitution, a good-looking result has to be explained before anything else, so it was investigated:

1. **Carry?** Spot +9.7% a year, carry +1.8%, costs −3.6%. Carry is not the source.
2. **Timing or exposure?** With the model's own positions shifted in time, the logit still ranks at the 100th percentile, so it is timing.
3. **Is it tradable?** Entering one FIX later cut the Sharpe from 0.75 to **0.06**.
4. **Market or fixing?** Lag-1 autocorrelation is **0.060 on FIX** returns (se 0.018) and **−0.005 on market closes**. A plain sign(rₜ) rule earns Sharpe 0.66 on FIX and 0.02 on market closes. Back-of-envelope check: 0.8 · ρ · σ · 252 ≈ 8.7% a year, which matches the 9.7% spot P&L.

→ **Conclusion:** the "signal" is a property of the official fixing series, which cannot be traded once it has been observed. It is not a property of the market. These diagnostics were added to the pipeline (`a4_fix_vs_market`, P&L decomposition, timing null, execution-lag Sharpe). They are reported but were not used to choose anything.

**Binomial test.** Tested against a direction-blind strategy with the same long/short mix (p₀ ≈ 0.508). Against the raw up-day share, every p is ≈ 0, a false discovery, because the models are short USD about 63% of the time.

**Final verdict.** The rule was fixed before the run: bootstrap p, matched-binomial p and DM p must all be below α = 0.05/9 = 0.0056. Result: **0 of 9 combinations show an edge.** Logit log loss is worse than naive (DM p for "better" = 0.92); LightGBM's DM p = 0.078.

---

## 3. Part B — volatility, VaR, limits

### B1 Volatility forecasts (3,005 forecasts, 1,000-day window, 151 refits every 20 days)

| rank | model | QLIKE | DM vs GARCH (p) | MZ slope |
|---|---|---|---|---|
| 1 | GARCH(1,1)-t | **1.496** | — | 0.98 |
| 2 | GJR-GARCH(1,1,1)-t | 1.499 | 0.82 | 0.79 |
| 3 | EWMA λ=0.94 | 1.524 | 0.06 | 0.81 |
| 4 | HAR | 1.540 | <0.001 | 0.89 |
| 5 | LightGBM log r² | 1.624 | 0.002 | 0.43 |

- GARCH: mean α+β = 0.950 (half-life about 14 days), ν ≈ 6.9, 100% converged.
- **Asymmetry sign check (required by the spec):** GJR fitted on r gives γ = −0.124 (t = −4.4). For USD/MXN, the bad news is a positive return. The model is therefore fitted on −r, where γ = +0.124 > 0 in 100% of refits.
- Parkinson robustness proxy: same top two (order swapped, difference not significant); LightGBM last.
- **LightGBM failed** (MZ slope 0.43, smearing factor about 4). It is kept in the tables as a failed model.
- Bugs fixed on the way: GARCH parameter names (`alpha[1]`), and the statsmodels `wald_test` call signature.

### B2–B3 VaR / ES backtests (99%, 11 models × 2 exposures, 30 expected breaches)
- Long MXN (the relevant tail), passing Kupiec + conditional coverage with no red window: EWMA-FHS, GARCH-FHS, GARCH-t, GJR-FHS, GJR-t, HAR-t.
- Long USD: GARCH-t and GJR-t **fail** with 17 breaches (too conservative).
- **Finding:** returns are right-skewed, so a symmetric t is too thin on the peso-sell-off side and too fat on the rally side. FHS keeps the skew.
- HS-250 and both LightGBM VaRs fail long MXN (52–57 breaches, red windows).
- **Choice rule** (coded before the run): pass both exposures, then the lowest long-MXN average VaR → **HAR-t** (39 breaches, Kupiec p 0.12, CC p 0.08, 76% green / 24% yellow / 0% red). GARCH-FHS is a close second with a 3.3% higher average VaR. Both are reported; the rule was not changed after the results came in.
- The peak VaR (7.4%) is on 2020-04-06, just after the March 2020 window. It was checked against the data and is real, not a bug.

### B4 Volatility targeting on the peso carry trade (sized with GARCH, the QLIKE winner)

| | fixed 1× | vol-targeted 10% |
|---|---|---|
| Sharpe | 0.23 | 0.26 |
| volatility | 11.9% | 10.0% |
| max drawdown | −33.6% | −31.2% |
| March 2020 | −21.2% | −7.6% |
| worst month | −21.2% (2020-03) | −7.6% (2026-09) |

The maximum drawdown for both was 2015-01-12 → 2017-01-10, a slow depreciation at 13.7% volatility. The targeted position averaged 0.84× there, so volatility targeting barely helped.

### B5 Limit
HAR-t, long MXN, USD 10M:
- Average VaR USD 183k; 95th-percentile VaR USD 264k; peak USD 742k.
- Budget 0.5% × USD 50M = USD 250k → **static limit USD 9.0M**, plus a dynamic cut to budget ÷ today's VaR. GARCH-FHS would give USD 8.5M.
- At the static limit the worst realised day lost USD 664k (2.7× the budget). A stress limit should sit next to the VaR limit.

---

## 4. Report, tests and fact-checking

- `src/report.py` builds `report/report.md` and the headline chart. Every number is read from `report/tables/`.
- **Fact-check corrections before commit.** Two statements written from intuition were wrong and were fixed to come from the data:
  1. The vol-targeted worst month is **2026-09**, not March 2020.
  2. On US election night 2016 the targeted position was **0.67×**, not full size, and the move cost 4.95% in one day.

  The report now computes drawdown dates and worst months programmatically.
- **Tests (14, all passing):**
  - feature truncation, and a `shift(-1)` feature that must fail;
  - target alignment, and target shift changing accuracy (≈0.5 → >0.95);
  - volatility forecasts for day j ignore x_j;
  - Kupiec LR = 1.9568 against the hand-computed example (T = 250, x = 5), and zero breaches;
  - Christoffersen catches clustered breaches;
  - Student-t quantile and ES against numerical integration;
  - DM sign and power;
  - carry sign, carry booking and cost booking.
- **Fresh-clone check:** `git clone` → copy `.env` → `make setup && make all` took 1 min 34 s. 14 tests pass, and every table, the report and the figures are **byte-identical** to the original run.

---

## 5. Results in one paragraph

Daily USD/MXN direction is not predictable in a tradable way. Nine model/threshold combinations were tried and none passes Bonferroni-adjusted tests. The best-looking one is an artefact of the Banxico FIX series that disappears when you trade one fixing later. Volatility is predictable: GARCH(1,1)-t forecasts best on QLIKE. Skew-aware VaR (FHS) and HAR-t pass Kupiec and Christoffersen on both exposures; HAR-t was chosen by a pre-stated rule. Volatility targeting cuts crash losses in a peso carry trade but not trend drawdowns. A USD 250k daily VaR budget supports a static peso limit of about USD 9M.

## 6. Publication

The repository was published on GitHub as `usdmxn-risk` (public) under the author's account.

## 7. Interactive dashboard

An interactive Streamlit + Plotly dashboard was added after publication (`app/dashboard.py`, `make app`). Design choices:

- **No new numbers.** The app reads `data/processed/` and calls the pipeline's own functions:
  - `positions`, `random_sign_positions`, `binom_tests`, `bootstrap_sharpe`, `dm_test`;
  - `std_t_quantile` / `std_t_es`, `historical_var`, `kupiec_pof`, `christoffersen`.

  The default view reproduces the report: Sharpe 0.75, Kupiec p 0.117, static limit USD 9.0M. A smoke test (`tests/test_app.py`) checks this, so the test count is now 15.
- **Raw data stays out of git.** The app runs locally on pipeline outputs, so the "no raw data committed" rule holds.
- **Changing the VaR level.**
  - Parametric-t VaR is recomputed at any level from the stored μ, σ² and ν.
  - HS-250 is recomputed from returns.
  - FHS quantiles were stored at 99% only, so FHS is shown at 99% (the app says so).
- **Traffic light at other levels.** The zones come from binomial cut-offs (cumulative probability 95% / 99.99%). At 99% these reproduce Basel's 4 / 9 exactly.
- **Bilingual.** The interface is in English and Russian, with a metrics glossary and Kupiec / multiple-testing calculators for interview preparation.
