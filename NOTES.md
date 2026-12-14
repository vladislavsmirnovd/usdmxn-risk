# NOTES

Stage log first (numbers printed by each stage, in the order they were run),
then every method in plain language, then answers to the interview questions.

## Stage log

### Stage 0 — data
- Banxico SIE catalogue check: `SF43718` = "Pesos por dólar … FIX", `SF43783` = "TIIE a 28 días" — both match.
- 4,263 FIX days, 2010-01-04 → 2026-12-14. FIX 12.92 → 19.87, peak 25.12 on 2020-03-24.
- Daily return sd 0.72% (11.4% annualised), skew +0.73 (peso sell-offs are the fat tail), excess kurtosis 6.8.
- Up-day share 0.479 — the peso strengthened slightly more often than it weakened.
- Carry for long USD averaged −4.9% a year and was negative on 100% of days (Mexican rates always above US rates).
- Lag-1 autocorrelation: r 0.059, r² 0.194, |r| 0.207 — volatility clusters, direction barely does.
- 0 FIX days dropped. WTI has four gaps longer than 5 business days (2011-05-10, 2011-05-31, 2011-06-21, 2015-01-30); oil is an optional series, so those days are kept and the oil feature is set to 0 (neutral) there.

### Stage A1 — features and look-ahead checks
- 18 features, 4,204 usable rows (first 60 days lost to the 60-day window).
- Truncation test: features recomputed on data cut at three dates equal the full-sample features → no feature uses the future.
- Target alignment check: logit accuracy 2015+ is 0.519 on the real target and **0.982** when the target is shifted one day back (it then equals the sign of a feature). The pipeline would catch a misaligned target.

### Stage A2 — walk-forward models (12 annual refits, 2015–2026, 3,004 test days)
| model | accuracy | AUC | log loss | Brier |
|---|---|---|---|---|
| naive | 0.515 | 0.508 | 0.6926 | 0.2497 |
| logit | 0.519 | 0.524 | 0.6977 | 0.2520 |
| LightGBM | 0.525 | 0.527 | 0.6911 | 0.2490 |

LightGBM early-stops after 10–24 trees every year: there is almost nothing to fit.

### Stage A3 — backtest (3 bp/side, with carry)
- logit (thr 0.02): Sharpe 0.75, 7.9% a year, max drawdown −27%; LightGBM (thr 0.02): Sharpe 0.31; buy-and-hold long USD: Sharpe −0.23 (carry costs 4.9% a year).
- Costs matter: logit Sharpe goes 0.98 / 0.75 / 0.52 / −0.04 at 1 / 3 / 5 / 10 bp. Turnover is about 120× notional a year.

### Stage A4 — is there an edge?
- 9 combinations tried (3 models × 3 thresholds), Bonferroni α = 0.0056.
- Diebold–Mariano on log loss vs naive: logit is *worse* (p for "better" 0.92), LightGBM p = 0.078.
- Binomial test against a direction-blind strategy with the same long/short mix: best p = 0.0006 (LightGBM, thr 0.05, which trades only 10% of days), but that combination has Sharpe 0.05 and a DM p of 0.078. Against the raw up-day share every p is ≈ 0 — misleading, because the models are short USD about 63% of the time and the peso strengthened on 52.6% of days.
- Sharpe bootstrap 95% CI: logit thr 0.02 [0.17, 1.36]; LightGBM thr 0.02 [−0.27, 0.91].
- **Verdict: no evidence of an edge for any model** under the rule fixed before the run: bootstrap p, matched-binomial p and DM p must all be below the Bonferroni level.
- Where the logit Sharpe comes from: spot +9.7% a year, carry +1.8%, costs −3.6%. FIX returns have lag-1 autocorrelation 0.060 (se 0.018); market close-to-close returns (yfinance) have −0.005, and a sign(rₜ) rule earns Sharpe 0.66 on FIX against 0.02 on market closes. Entering one FIX later drops the logit Sharpe from 0.75 to 0.06. The signal belongs to the FIX series, which you cannot trade at once you have already seen it, not to the market.

### Stage B1 — volatility forecasts (3,005 one-day-ahead forecasts, 151 refits)
| model | QLIKE | DM vs GARCH (p) | MZ slope | MZ R² |
|---|---|---|---|---|
| GARCH(1,1)-t | **1.496** | — | 0.98 | 0.116 |
| GJR-GARCH(1,1,1)-t | 1.499 | +0.23 (0.82) | 0.79 | 0.104 |
| EWMA λ=0.94 | 1.524 | +1.87 (0.06) | 0.81 | 0.093 |
| HAR | 1.540 | +4.10 (<0.001) | 0.89 | 0.069 |
| LightGBM on log r² | 1.624 | +3.05 (0.002) | 0.43 | 0.016 |

- GARCH: mean α+β = 0.950 (shocks have a half-life of about 14 days), mean ν = 6.9 (fat tails), converged in 100% of refits.
- Asymmetry: GJR fitted on r gives γ = −0.124 (t = −4.4). For USD/MXN the bad news is a *positive* return, so the model is fitted on −r, where γ = +0.124 > 0 in 100% of refits.
- Parkinson proxy (robustness check): same top two in swapped order (GJR 0.352 vs GARCH 0.355, DM p 0.62); LightGBM still last.
- LightGBM **failed**: early stopping keeps about 49 trees; the smearing factor is about 4 (log r² is very noisy); the MZ slope of 0.43 means its forecasts swing too much. It stays in the report as a failed model.

### Stage B2–B3 — VaR / ES backtests (99%, 3,005 days, 30 expected breaches)
- Long MXN (the relevant tail), passing Kupiec + conditional coverage with no red window: EWMA-FHS, GARCH-FHS, GARCH-t, GJR-FHS, GJR-t, HAR-t.
- Long USD, passing: all FHS models except LightGBM, plus EWMA-t, HAR-t, LightGBM-t and HS-250. GARCH-t and GJR-t **fail** (17 breaches, too conservative).
- Why: returns are right-skewed (+0.73). A symmetric t puts the same tail on both sides, so it is too thin for peso sell-offs and too fat for peso rallies. FHS takes the asymmetry from the data.
- HS-250 and LightGBM fail on long MXN: 52–57 breaches and red windows. Historical simulation reacts to a new regime only after the shock is inside its window.
- Choice rule (fixed upfront): pass both exposures, then lowest long-MXN average VaR → **HAR-t** (39 breaches, Kupiec p 0.12, CC p 0.08). GARCH-FHS is the close second (38 breaches, p 0.16 / 0.09) with a 3% higher average VaR.

### Stage B4 — volatility targeting on a peso carry trade
| | fixed 1× | vol-targeted 10% |
|---|---|---|
| annual return | 2.7% | 2.6% |
| volatility | 11.9% | 10.0% |
| Sharpe | 0.23 | 0.26 |
| max drawdown | −33.6% | −31.2% |
| worst month | −21.2% (Mar 2020) | −7.6% |
| March 2020 | −21.2% | −7.6% |

The carry earns about +5% a year, and the peso's spot moves eat about half of it. The maximum drawdown (Jan 2015 → Jan 2017) was a slow depreciation at normal volatility, so volatility targeting barely helped there.

### Stage B5 — limit
HAR-t, long MXN, USD 10M: average 99% VaR USD 183k, 95th-percentile VaR USD 264k, peak USD 742k (Apr 2020). With a VaR budget of 0.5% × USD 50M = USD 250k → **static limit USD 9.0M**, plus a dynamic cut to budget ÷ today's VaR (USD 3.4M at the 2020 peak). GARCH-FHS would give USD 8.5M.

---

## Methods in plain language

**Data alignment.** The Banxico FIX is fixed around noon in Mexico City, before the US close. Any US number for day t (VIX close, Fed funds) is therefore not known at the FIX of day t, so every macro series enters with a one-business-day lag. TIIE is lagged too, to be safe. Gaps of up to 5 business days are forward-filled. Carry for a long-USD position = (US rate − Mexico rate)/252 per day, which has been negative every single day since 2010.

**Walk-forward validation.** Train on everything up to 31 December, predict the next year, roll forward. Each prediction only uses the past, the way a live model would.

**Naive / logistic / LightGBM.** Naive always predicts the training-window base rate. Logistic regression is linear in standardised features with an L2 penalty. LightGBM is boosted trees: early stopping on the last 20% of the training window picks the number of trees, then the model is refit on the whole window.

**Cost-aware backtest.** P&L = position × next-day return + position × carry − 3 bp × |change in position|. A flip from long to short pays twice.

**Binomial test against a matched baseline.** Hit rate = share of days the position had the right sign. A strategy that ignores direction but is short 63% of the time would hit long share × up share + short share × down share ≈ 50.8%, not 50%. That is the null.

**Diebold–Mariano.** Takes the daily difference between two forecasts' losses and tests whether its mean is zero. Long-run (Newey–West) variance handles autocorrelation; the Harvey–Leybourne–Newbold factor and t-distribution fix small-sample over-rejection.

**Stationary block bootstrap.** Resamples blocks of days (mean length 20) instead of single days, to keep volatility clustering, then recomputes the Sharpe 2,000 times. The 2.5% and 97.5% quantiles give the 95% interval.

**Random-strategy and timing nulls.** (1) Same exposure, random sign with the same expected turnover: is the model better than chance? (2) The model's own positions shifted in time: is it the *timing* that matters, or just being on the carry side?

**Bonferroni.** 9 combinations tried, so each claim needs p < 0.05/9 = 0.0056. With 9 tries, one false "discovery" at 5% has a 37% chance.

**EWMA (RiskMetrics).** σ²ₜ₊₁ = 0.94 σ²ₜ + 0.06 r²ₜ. No parameters are estimated, and it assumes no long-run mean, so the forecast never mean-reverts.

**GARCH(1,1)-t.** σ²ₜ₊₁ = ω + α r²ₜ + β σ²ₜ, with Student-t shocks. Like EWMA, but with a long-run variance ω/(1−α−β) that forecasts revert to; the t-distribution allows fat tails.

**GJR-GARCH.** Adds γ·r²ₜ·1{bad shock}. For USD/MXN the bad shock is a peso sell-off (r > 0), so the model is fitted on −r.

**HAR.** Regresses tomorrow's r² on today's r² and its 5-day and 22-day averages: daily, weekly and monthly traders reacting at different speeds. Plain OLS, long memory without a filter.

**LightGBM on log r².** Trees on lagged log r², 5/22-day averages, EWMA and VIX. Logs tame the outliers, but exp(E[log]) underestimates the mean, so the back-transform multiplies by the average exp(residual) (Duan smearing), taken from held-out data.

**QLIKE.** L = proxy/σ̂² − ln(proxy/σ̂²) − 1. r² is a very noisy but unbiased proxy for the true variance. QLIKE (and MSE) give the same model ranking with a noisy proxy as with the true variance (Patton 2011). QLIKE also penalises under-prediction of variance more than over-prediction, which is the expensive error in risk. MSE is dominated by a few crisis days.

**Mincer–Zarnowitz.** Regress the realised proxy on the forecast: a good forecast has intercept 0 and slope 1. A slope below 1 means the forecast swings too much.

**VaR and ES.** VaR 99% = the loss exceeded on 1 day in 100. ES = the average loss on those days, so it also measures how bad the tail is. Parametric: σ̂ × the Student-t quantile, with ES from the closed form. FHS: σ̂ × the empirical quantile of the model's own standardised residuals, which keeps any skew. HS-250: the 1% quantile of the last 250 returns.

**Kupiec POF.** Likelihood ratio: is the breach rate x/T consistent with 1%? χ²(1).

**Christoffersen.** Independence: is a breach more likely the day after a breach (clustering = the model reacts too slowly)? χ²(1). Conditional coverage = Kupiec + independence, χ²(2).

**Basel traffic light.** Breaches in the last 250 days: 0–4 green, 5–9 yellow (capital multiplier raised), 10+ red (the model is presumed wrong).

**Volatility targeting.** Position = min(10% annual / forecast vol, 2×). Small when volatility is high, large when it is low, so risk per day stays about constant.

---

## Interview questions

**1. Why is daily FX direction so hard to predict, while volatility is predictable?**
A liquid currency pair is close to an efficient market: any predictable drift gets traded away, and what is left is small relative to daily noise. Our models reach AUC 0.52 and accuracy 0.52, which is not distinguishable from the base rate. Volatility is different: there is nothing to arbitrage it away in the spot price, and information arrives in clusters (elections, Fed meetings, COVID). Large moves follow large moves. The data show it: the lag-1 autocorrelation of |r| is 0.21 against 0.06 for r. GARCH's α+β = 0.95 means a volatility shock keeps half its size about two weeks later.

**2. What is walk-forward validation and why is a random split wrong here?**
Walk-forward trains only on the past and tests on the following period, as a live model would. A random split puts 2020 days in training and their neighbours in the test set. Volatility, rate levels and regimes are persistent, so the model is tested on near-copies of what it learned, and the score is inflated. Features built on rolling windows overlap between neighbouring days as well. With time series you must never let the future leak into the fit; the truncation test in `tests/` checks this mechanically.

**3. Why test the hit rate against the up-day share and not 50%? What does DM compare?**
Because the base rates are not 50/50: the peso strengthened on 52.6% of days in 2015–2026. A strategy that is always short USD would "hit" 52.6% with zero skill. The fair benchmark is a direction-blind strategy with the same long/short mix, which reduces to the up-day share for an always-long strategy. Testing against the raw up-day share is also wrong when the model is mostly short: every p-value became ≈ 0 here, which would be a false discovery. Diebold–Mariano compares two *forecasts* on a loss function (daily log loss here, model vs naive) and asks whether the mean loss difference is zero, with HAC variance for autocorrelation. Logit lost to naive (its probabilities were overconfident) even though its sign happened to make money.

**4. How do transaction costs and carry change the backtest?**
Costs: the models change position about 120 times a year, so each basis point of cost costs about 1.2% a year. The logit Sharpe goes 0.98 → 0.75 → 0.52 → −0.04 at 1 / 3 / 5 / 10 bp. Carry: Mexican rates were above US rates throughout, so long USD pays about 4.9% a year. Buy-and-hold long USD made money on spot but lost overall (Sharpe −0.23). A direction model that leans short USD collects carry without any skill, which is why the timing null (shifting the model's own positions in time) matters. Here the logit beat it, but the gain comes from FIX autocorrelation that disappears when you enter one fixing later.

**5. GARCH vs EWMA vs HAR: assumptions, winner, why QLIKE.**
EWMA assumes no long-run variance: λ = 0.94 is fixed and forecasts never mean-revert. GARCH estimates ω, α, β, so it has a long-run level and reverts to it. With t shocks it handles fat tails. HAR assumes variance is driven by daily, weekly and monthly components and is estimated by OLS, so it is simple and robust but noisier at a one-day horizon. GARCH(1,1)-t won on QLIKE (1.496), with GJR statistically tied and EWMA close (DM p 0.06). HAR and LightGBM were significantly worse. QLIKE is right because the true variance is unobserved and r² is a one-observation noisy proxy. QLIKE (like MSE) ranks models correctly even with that noise, it does not blow up on crisis days the way MSE does, and it penalises under-forecasting variance more, which is the dangerous error.

**6. VaR vs ES; Kupiec and Christoffersen; Basel traffic light.**
VaR is a threshold ("we lose more than X on 1% of days") and says nothing about how much more. ES is the average loss beyond VaR, so it sees the shape of the tail, it is sub-additive (it rewards diversification) and Basel FRTB uses it at 97.5%. Kupiec checks the *number* of breaches: 39 against 30 expected over 3,005 days gives p 0.12, which is fine. Christoffersen checks *when* they happen: if breaches cluster, the model reacts too slowly. Conditional coverage combines both. The traffic light counts breaches in the last 250 days: green 0–4, yellow 5–9 (higher capital multiplier), red 10+ (the model is presumed broken). HAR-t spends 76% of windows in green, 24% in yellow and never goes red; HS-250 goes red in 8% of windows.

**7. Why does volatility targeting reduce drawdowns in a carry trade, and when does it fail?**
Carry trades lose in volatility spikes: carry currencies sell off when risk appetite collapses. Because volatility clusters, a spike is visible in the forecast within days and the position is cut (to 0.23× by 1 April 2020), so most of the crash happens at small size. That turned a −21% month into −7.6%. It fails in two cases. (a) A sudden jump: the first day of a shock is taken at whatever size yesterday's forecast allowed. On election night 2016 the position was still 0.67×, and the +7.4% FIX move cost 4.95% in one day, the targeted strategy's worst day. (b) A slow trend at normal volatility: 2015–2016 saw a 30% drawdown that volatility targeting barely reduced. The method controls volatility, not direction.

**8. How would you set an FX position limit from these numbers for a bank?**
Start from the risk appetite: say daily 99% VaR for the book may use 0.5% of capital. Pick a model that passes backtesting for the relevant tail (long MXN) without being needlessly conservative. Size the *static* limit on a stressed VaR rather than today's calm VaR, here the 95th percentile of the model's history: budget USD 250k ÷ 2.64% ≈ USD 9M. A limit sized on today's VaR (1.6%) would allow USD 15M and would be breached as soon as volatility rose. Add a dynamic rule: when the model's VaR rises, the allowed position falls to budget ÷ VaR. Check ES and stress losses as well: at USD 9M the worst historical day lost USD 664k, 2.7× the VaR budget, so a separate stress-loss limit (e.g. a 2016- or 2020-style shock) should sit next to the VaR limit. Review the limit when the backtest moves into the yellow zone.
