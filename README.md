# USD/MXN: what part of FX risk is predictable?

**Daily USD/MXN direction was not predictable in a tradable way: no model passes Bonferroni-adjusted tests after costs, and the best-looking signal is an artefact of the Banxico FIX series that disappears when you trade one fixing later. Volatility was predictable (GARCH(1,1)-t is best on QLIKE), and the 99% VaR model that passed is HAR-t: Kupiec and Christoffersen pass for both long-MXN and long-USD exposures over 3,005 out-of-sample days, with no red Basel window and GARCH-FHS a close second.**

![headline](report/figures/headline.png)

Daily Banxico FIX 2010–2026, walk-forward from 2015. Full risk note: [`report/report.md`](report/report.md). Every method in plain language, plus the stage log: [`NOTES.md`](NOTES.md). Project rules: [`CONSTITUTION.md`](CONSTITUTION.md). Full build history and results: [`HISTORY.md`](HISTORY.md).

## How it works

```mermaid
flowchart LR
    D["Banxico FIX + TIIE<br/>FRED VIX, Fed funds, WTI<br/>yfinance OHLC"] --> P["fx.parquet<br/>macro lagged 1 day<br/>carry = (US − MX)/252"]
    P --> A["Part A · direction<br/>walk-forward logit / LightGBM<br/>costs + carry backtest"]
    A --> AT["edge tests<br/>binomial · DM · bootstrap<br/>Bonferroni · execution lag"]
    P --> B["Part B · volatility<br/>EWMA · GARCH · GJR · HAR · LightGBM"]
    B --> V["99% VaR / ES<br/>t · FHS · HS-250"]
    V --> VT["Kupiec · Christoffersen<br/>Basel traffic light"]
    VT --> L["position limit"]
    B --> C["vol-targeted carry trade"]
```

Full walkthrough with every result and chart: **[docs/OVERVIEW.md](docs/OVERVIEW.md)**.

![results overview](report/figures/results_overview.png)

## Results at a glance

| Question | Answer |
|---|---|
| Can a model call tomorrow's direction after costs? | No. Logistic / LightGBM AUC 0.52–0.53, log loss no better than a constant (DM p 0.92 / 0.08), hit rate not significant against a same-mix baseline. |
| Best volatility model (QLIKE, 2015–2026) | GARCH(1,1)-t; GJR-GARCH tied (DM p 0.82); EWMA, HAR and LightGBM worse. |
| Which 99% VaR passes? | FHS on GARCH / GJR / EWMA and HAR-t pass on both exposures. Symmetric-t GARCH is too conservative for long USD (17 breaches against 30 expected) because returns are right-skewed. HS-250 goes red. |
| Does vol targeting help a peso carry trade? | It cut the March 2020 loss from −21% to −8% and the Sharpe rose 0.23 → 0.26. Max drawdown barely moved (−34% → −31%): that loss was a slow trend at normal volatility, not a spike. |
| Limit for a USD 10M peso position | VaR budget 0.5% of USD 50M = USD 250k → static limit **USD 9M**, cut further when the model's VaR rises. |

## Run it

```bash
cp .env.example .env          # add a free Banxico SIE token: https://www.banxico.org.mx/SieAPIRest/service/v1/token
make setup                    # Python 3.11 venv + pinned requirements (uses uv if installed)
make all                      # download -> dataset -> Part A -> Part B -> report -> pytest
```

Stages can be run on their own: `make data`, `make direction`, `make vol`, `make var`, `make report`, `make test`. The full run takes about a minute on a laptop CPU. All assumptions (costs, windows, quantiles, seed = 42) are in [`config.yaml`](config.yaml).

## Data

| Series | Source | Id | Use |
|---|---|---|---|
| USD/MXN FIX | Banxico SIE | SF43718 | main price series |
| TIIE 28d | Banxico SIE | SF43783 | carry |
| Fed funds effective | FRED | DFF | carry |
| VIX | FRED | VIXCLS | feature |
| WTI | FRED | DCOILWTICO | feature |
| USD/MXN OHLC | yfinance | MXN=X | Parkinson proxy, FIX-vs-market check |

Both Banxico ids are checked against the SIE catalogue before download. The FIX is set around noon in Mexico City, so every US and macro series enters with a one-business-day lag. A truncation test proves that no feature uses the future.

## Layout

```
data/download.py        raw downloads (cached in data/raw, git-ignored)
src/dataset.py          alignment -> data/processed/fx.parquet
src/features.py         A1 features, target, look-ahead truncation test
src/direction.py        A2 walk-forward naive / logistic / LightGBM
src/backtest.py         A3 cost- and carry-aware backtest, random-sign strategies
src/tests_stats.py      A4 binomial, Diebold–Mariano (HLN), block bootstrap, Bonferroni
src/volatility.py       B1 EWMA, GARCH-t, GJR-t, HAR, LightGBM; QLIKE / MZ / DM
src/var.py              B2 parametric-t, FHS and HS VaR / ES, two exposures
src/var_backtest.py     B3 Kupiec, Christoffersen, traffic light, stress windows
src/vol_target.py       B4 volatility-targeted carry trade
src/limits.py           B5 VaR -> money -> position limit
src/report.py           report/report.md + headline chart, numbers read from tables
tests/                  look-ahead, target shift, Kupiec hand example, carry sign, VaR formulas
```

## Honest caveats

- The FIX is an official fixing, not a tradable close. Direction results apply to that series.
- Costs are a flat 3 bp per side (a grid of 1–10 bp is reported). Carry uses Fed funds and TIIE rather than forward points.
- Nothing was tuned on 2015+: hyper-parameters come from the spec, and the VaR choice rule was written before the backtest ran. Every model tried is reported, including the ones that failed: LightGBM for volatility, HS-250 and the symmetric-t models for VaR.
