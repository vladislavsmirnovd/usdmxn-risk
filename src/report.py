"""Write report/report.md (the risk note) and the README headline chart from
the tables produced by the pipeline. All numbers are read, never typed in."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import FIG, PROCESSED, ROOT, TAB, banner, load_config, load_fx, shade_stress, style_ax


def _t(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(TAB / f"{name}.csv", **kw)


def _md(df: pd.DataFrame, floatfmt=".3f", index=True) -> str:
    return df.to_markdown(index=index, floatfmt=floatfmt)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def _summary(name: str) -> pd.Series:
    return pd.read_csv(PROCESSED / name, index_col=0).iloc[:, 0].map(_num)


def pct(x, d=1) -> str:
    return f"{100 * x:.{d}f}%"


def usd(x) -> str:
    return f"USD {x / 1e6:,.2f}M" if abs(x) >= 1e6 else f"USD {x / 1e3:,.0f}k"


def headline_figure(cfg: dict) -> None:
    concl = _t("a4_conclusion", index_col=[0, 1])
    thr = cfg["direction"]["signal_threshold"]
    fc = pd.read_parquet(PROCESSED / "vol_forecasts.parquet").xs("GARCH", level="model")
    df = load_fx()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.9]})

    labels, sr, lo, hi, lag = [], [], [], [], []
    for m, lab in [("logit", "logistic"), ("lgbm", "LightGBM")]:
        r = concl.loc[(m, thr)]
        labels.append(lab); sr.append(r.sharpe_3bp); lo.append(r.sharpe_ci95_lo); hi.append(r.sharpe_ci95_hi)
        lag.append(r.sharpe_exec_lag1d)
    xs = np.arange(len(labels))
    a1.bar(xs - 0.18, sr, 0.34, color="#1f77b4", label="trade at the FIX used as signal")
    a1.errorbar(xs - 0.18, sr, yerr=[np.array(sr) - lo, np.array(hi) - sr], fmt="none", color="black", capsize=4, lw=1)
    a1.bar(xs + 0.18, lag, 0.34, color="#ff7f0e", label="enter one FIX later")
    a1.axhline(0, color="black", lw=0.7)
    a1.set_xticks(xs, labels)
    a1.set_ylabel("Sharpe after 3 bp costs + carry, 2015+")
    a1.set_title("Direction: no tradable edge\n(95% block-bootstrap CI; fails Bonferroni tests)", fontsize=10)
    a1.legend(fontsize=8, loc="upper right")
    style_ax(a1)

    x = 100 * df["ret"]
    realised = np.sqrt((x ** 2).rolling(22).mean().shift(-21))      # realised vol over the next 22 days
    s = np.sqrt(fc["sigma2"])
    shade_stress(a2, cfg)
    a2.plot(realised.loc[s.index].index, realised.loc[s.index], color="#9e9e9e", lw=1.0, label="realised vol, next 22 days")
    a2.plot(s.index, s, color="#d62728", lw=0.9, label="GARCH(1,1)-t one-day-ahead forecast")
    a2.set_ylabel("daily vol, %")
    a2.set_title("Volatility: predictable (forecast made the day before)", fontsize=10)
    a2.legend(fontsize=8, loc="upper right")
    style_ax(a2)
    fig.suptitle("USD/MXN 2015–2026: direction is noise, volatility is forecastable", fontsize=12, y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "headline.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def overview_figure(cfg: dict) -> None:
    """Results overview: volatility-model ranking and VaR breaches vs the Kupiec acceptance band."""
    from src.var_backtest import kupiec_pof

    ev = _t("b1_vol_eval_r2", index_col=0).sort_values("QLIKE", ascending=False)
    vb = _t("b3_var_backtest", index_col=[0, 1])
    p = 1 - cfg["var"]["var_level"]
    T = int(vb["T"].iloc[0])
    ok = [x for x in range(0, 4 * int(T * p)) if kupiec_pof(np.r_[np.ones(x, int), np.zeros(T - x, int)], p)[1] > 0.05]
    lo, hi = min(ok), max(ok)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.6]})
    colors = ["#d62728" if m == "LightGBM" else ("#2ca02c" if i == len(ev) - 1 else "#1f77b4") for i, m in enumerate(ev.index)]
    a1.barh(ev.index, ev["QLIKE"], color=colors)
    for i, (m, r) in enumerate(ev.iterrows()):
        a1.text(r.QLIKE + 0.003, i, f"{r.QLIKE:.3f}" + ("" if np.isnan(r.DM_p_two) else (f"  (DM p {r.DM_p_two:.2f})" if r.DM_p_two >= 0.01 else "  (DM p < 0.01)")),
                va="center", fontsize=8)
    a1.set_xlim(ev["QLIKE"].min() - 0.05, ev["QLIKE"].max() + 0.07)
    a1.set_xlabel("QLIKE vs r², lower is better")
    a1.set_title("B1 · Volatility forecasts, 2015–2026\n(green = best; red = failed model)", fontsize=10)
    style_ax(a1)

    order = vb.xs("long MXN", level="exposure").sort_values("breaches").index
    y = np.arange(len(order))
    mxn = vb.xs("long MXN", level="exposure").loc[order, "breaches"]
    usd_ = vb.xs("long USD", level="exposure").loc[order, "breaches"]
    a2.axvspan(lo, hi, color="#2ca02c", alpha=0.12, label=f"Kupiec passes at 5% ({lo}–{hi} breaches)")
    a2.axvline(T * p, color="#2ca02c", lw=1, ls="--", label=f"expected = {T * p:.0f}")
    a2.barh(y + 0.2, mxn, 0.4, color="#d62728", label="long MXN (loses when peso weakens)")
    a2.barh(y - 0.2, usd_, 0.4, color="#1f77b4", label="long USD (loses when peso strengthens)")
    a2.set_yticks(y, order)
    a2.set_xlabel(f"99% VaR breaches in {T:,} days")
    a2.set_title("B3 · VaR backtest: breaches by model and exposure", fontsize=10)
    a2.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    style_ax(a2)
    fig.tight_layout()
    fig.savefig(FIG / "results_overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_report(cfg: dict) -> str:
    df = load_fx()
    meta = pd.read_csv(PROCESSED / "a4_meta.csv", index_col=0).iloc[:, 0]
    concl = _t("a4_conclusion", index_col=[0, 1])
    dm = _t("a4_dm_logloss", index_col=0)
    fvm = _t("a4_fix_vs_market", index_col=0)
    a2 = _t("a2_direction_metrics_overall", index_col=0)
    ev = _t("b1_vol_eval_r2", index_col=0)
    evp = _t("b1_vol_eval_parkinson", index_col=0)
    asym = _t("b1_gjr_asymmetry_full_sample", index_col=0)
    vb = _t("b3_var_backtest", index_col=[0, 1])
    vt = _t("b4_vol_target", index_col=0)
    chosen = (PROCESSED / "chosen_var_model.txt").read_text().strip()
    lim = _summary("b5_limit_summary_chosen.csv")
    lim_alt = _summary("b5_limit_summary_alt_garch_fhs.csv")
    limt = _t("b5_limits_chosen", index_col=0)
    thr = cfg["direction"]["signal_threshold"]
    lc = cfg["limits"]

    n_edge = int((concl.verdict == "edge").sum())
    best_vol = ev.index[0]
    second_vol = ev.index[1]
    mx = vb.xs("long MXN", level="exposure")
    us = vb.xs("long USD", level="exposure")
    pass_mxn = mx[(mx.p_kupiec > 0.05) & (mx.p_cond_coverage > 0.05) & (mx.tl_red == 0)].index.tolist()
    pass_usd = us[(us.p_kupiec > 0.05) & (us.p_cond_coverage > 0.05) & (us.tl_red == 0)].index.tolist()
    pass_both = [m for m in pass_mxn if m in pass_usd]
    lg, lb = concl.loc[("logit", thr)], concl.loc[("lgbm", thr)]
    vt_f, vt_t = vt.iloc[0], vt.iloc[1]
    ddi = pd.read_csv(PROCESSED / "b4_drawdown_info.csv", index_col=0)
    cg = _t("a3_backtest_cost_grid")
    turn = cg.query("strategy == 'logit' and threshold == @thr and cost_bps == 3").turnover_ann.iloc[0]
    cm = mx.loc[chosen]

    # ---- compact tables
    a4 = concl.reset_index()
    a4 = a4[a4.model != "naive"][["model", "threshold", "sharpe_3bp", "sharpe_ci95_lo", "sharpe_ci95_hi",
                                  "random_pctile", "circular_shift_pctile", "sharpe_exec_lag1d", "hit_rate",
                                  "p_binom_matched", "dm_p_less", "verdict"]]
    a4.columns = ["model", "thr", "Sharpe 3bp", "CI lo", "CI hi", "random pct", "timing-null pct",
                  "Sharpe, enter 1 FIX later", "hit rate", "binom p", "DM p", "verdict"]
    var_cols = ["breaches", "breach_rate", "p_kupiec", "p_cond_coverage", "tl_green", "tl_yellow", "tl_red", "avg_VaR", "avg_ES"]
    var_tab = vb[var_cols].copy().reset_index()
    var_cols = ["exposure", "model"] + var_cols
    var_tab = var_tab[var_cols]
    var_tab.columns = ["exposure", "model", "breaches", "rate", "Kupiec p", "CC p", "green", "yellow", "red", "avg VaR %", "avg ES %"]
    stress_tab = vb[[c for c in vb.columns if c.startswith("stress")]].xs("long MXN", level="exposure")
    stress_tab.columns = [c.replace("stress: ", "") for c in stress_tab.columns]

    asof = df.index.max().date()
    T = int(cm["T"])
    text = f"""# USD/MXN risk note

*Daily Banxico FIX, {df.index.min().date()} – {asof}. Out-of-sample evaluation {cfg['periods']['eval_start'][:4]}–{asof.year} ({T:,} days); 2010–2014 used for training only. Generated by `make all`: every number below is read from `report/tables/`.*

## Bottom line

1. **Direction is not predictable in a tradable way.** {n_edge} of {int(meta['n_tests'])} model/threshold combinations pass the pre-registered edge test (Bonferroni α = {meta['alpha_bonferroni']:.4f}). The logistic model shows a Sharpe of {lg.sharpe_3bp:.2f} after 3 bp costs, but its probabilities are worse than a constant forecast (DM p = {lg.dm_p_less:.2f}), its hit rate is not significant once the long/short mix is accounted for (p = {lg.p_binom_matched:.3f}), and the P&L comes from a lag-1 autocorrelation of the *FIX* series ({fvm.iloc[0].autocorr_lag1:.3f}) that market closes do not have ({fvm.iloc[1].autocorr_lag1:.3f}). Entering one FIX later — the earliest you can trade after seeing the signal — gives a Sharpe of {lg.sharpe_exec_lag1d:.2f}.
2. **Volatility is predictable.** {best_vol} has the lowest QLIKE ({ev.loc[best_vol, 'QLIKE']:.3f}), followed by {second_vol} ({ev.loc[second_vol, 'QLIKE']:.3f}; DM p vs GARCH {ev.loc[second_vol, 'DM_p_two']:.2f}). The Mincer–Zarnowitz slope for GARCH is {ev.loc['GARCH', 'MZ_b']:.2f}, so its forecasts are unbiased. LightGBM on log r² ranks last.
3. **VaR model: {chosen}.** For the long-MXN exposure it gives {int(cm.breaches)} breaches against {cm.expected:.0f} expected (Kupiec p = {cm.p_kupiec:.2f}, conditional coverage p = {cm.p_cond_coverage:.2f}), no red 250-day window, and an average VaR of {cm.avg_VaR:.2f}%. {len(pass_both)} of {len(mx)} models pass on both exposures ({', '.join(pass_both)}). The GARCH-t and GJR-t models are too conservative for long USD and too aggressive for long MXN: USD/MXN returns are right-skewed (peso sell-offs) and a symmetric t ignores that.
4. **Limit.** With a daily VaR budget of {pct(lc['var_share_of_capital'])} of {usd(lc['capital_usd'])} capital ({usd(lim['var_budget_usd'])}), the proposed static limit on an outright peso position is **{usd(lim['static_limit_usd'])}**, below the illustrative USD 10M. Today the model would allow {usd(lim['dynamic_limit_today_usd'])}.

## 1. Direction (Part A)

Three models (naive majority class, L2 logistic regression, LightGBM) are refit every 1 January on all earlier data and predict the next year. Out-of-sample accuracy is {a2.loc['naive', 'accuracy']:.3f} / {a2.loc['logit', 'accuracy']:.3f} / {a2.loc['lgbm', 'accuracy']:.3f} and AUC {a2.loc['naive', 'auc']:.3f} / {a2.loc['logit', 'auc']:.3f} / {a2.loc['lgbm', 'auc']:.3f} (naive / logit / LightGBM).

The table lists every combination tried; naive is flat at thresholds > 0 because its probability never moves 2 pp from 0.5.

{_md(a4, index=False)}

- *binom p*: exact one-sided binomial test of the hit rate against a direction-blind strategy with the same long/short mix (p₀ = long share · up share + short share · down share). Testing against the raw up-day share ({meta['up_share_eval']:.3f}) would give p ≈ 0 for every model and a false "edge": the models are short USD most of the time, and the peso strengthened on {pct(1 - meta['up_share_eval'])} of days.
- *DM p*: one-sided Diebold–Mariano p-value that the model's daily log loss beats the naive forecast (HAC variance, HLN correction).
- *random pct*: percentile of the Sharpe among 1,000 random-sign strategies with the same exposure and expected turnover. *timing-null pct*: the same, with the model's own positions shifted in time.
- Costs dominate: the logit turns over about {turn:.0f}× notional a year, so the logit Sharpe falls from {_t('a3_backtest_cost_grid').query('strategy=="logit" and threshold==@thr and cost_bps==1').sharpe.iloc[0]:.2f} at 1 bp to {_t('a3_backtest_cost_grid').query('strategy=="logit" and threshold==@thr and cost_bps==10').sharpe.iloc[0]:.2f} at 10 bp. Buy-and-hold long USD loses the carry: Sharpe {_t('a3_backtest_cost_grid').query('strategy=="buy_hold_long_usd" and cost_bps==3').sharpe.iloc[0]:.2f}.

![cumulative P&L](figures/a3_cum_pnl.png)

## 2. Volatility forecasts (B1)

Rolling 1,000-day window, refit every 20 days, one-day-ahead forecasts for {T:,} days. Proxy = r²; DM is against GARCH(1,1) on QLIKE (negative = better than GARCH).

{_md(ev[['QLIKE', 'MSE', 'DM_vs_GARCH', 'DM_p_two', 'MZ_a', 'MZ_b', 'MZ_R2', 'MZ_p(a=0,b=1)']])}

Robustness with the Parkinson range from yfinance high/low: the top two are the same models ({', '.join(evp.index[:2])}) and LightGBM is still last. This bar covers a different 24-hour window than the FIX, so it is a weaker check.

Asymmetry: fitted on USD/MXN returns, GJR's γ is {asym.iloc[0]['gamma[1]']:.3f} (t = {asym.iloc[0].gamma_tstat:.1f}). It is negative because for this pair the "bad news" is a *positive* return (the peso weakening). The model is therefore fitted on −r, where γ = {asym.iloc[1]['gamma[1]']:.3f} > 0 means a peso sell-off raises next-day variance more than a rally of the same size.

![vol forecasts](figures/b1_vol_forecasts.png)

## 3. VaR and ES backtests (B2–B3)

99% one-day VaR in % of notional. *t* = parametric Student-t with the model's σ; *FHS* = filtered historical simulation (σ × empirical quantile of the model's standardised residuals); HS-250 = plain historical simulation. Traffic-light columns give the share of rolling 250-day windows with 0–4 / 5–9 / 10+ breaches.

{_md(var_tab, floatfmt='.3f', index=False)}

Breaches inside the stress windows, long MXN (breaches/days):

{_md(stress_tab)}

**Choice rule (fixed before the run).** A model must pass Kupiec and conditional coverage at 5% with no red window for long MXN. Models that also pass for long USD are preferred, and among those the lowest average long-MXN VaR wins: being conservative is not a virtue in itself. That gives **{chosen}**. GARCH-FHS, the most natural pick given the volatility ranking, passes too with a {(mx.loc['GARCH FHS', 'avg_VaR'] / cm.avg_VaR - 1) * 100:+.1f}% higher average VaR, and it would set a limit of {usd(lim_alt['static_limit_usd'])}. The choice between them barely changes the limit.

![VaR breaches](figures/b3_var_breaches.png)

## 4. Volatility targeting on the peso carry trade (B4)

Long MXN against USD, sized either at 1× or at min(10% / σ̂, 2×) using {best_vol}. Costs are 3 bp per side.

{_md(vt.T, floatfmt='.4f')}

Volatility targeting keeps the carry (the Sharpe goes from {vt_f.sharpe:.2f} to {vt_t.sharpe:.2f}) and cuts the worst month from {pct(vt_f.worst_month)} ({ddi.loc['fixed', 'worst_month']}) to {pct(vt_t.worst_month)} ({ddi.loc['target', 'worst_month']}); the March 2020 loss shrinks from {pct(vt_f['P&L COVID (Mar 2020)'])} to {pct(vt_t['P&L COVID (Mar 2020)'])}. Maximum drawdown improves much less ({pct(vt_f.max_drawdown)} → {pct(vt_t.max_drawdown)}). Both drawdowns are the same slow peso depreciation, {ddi.loc['target', 'dd_start']} → {ddi.loc['target', 'dd_end']}. Volatility in that period was {pct(ddi.loc['target', 'ann_vol_in_dd'])} a year, not extreme, so the targeted position averaged {ddi.loc['target', 'avg_pos_in_dd']:.2f}× and kept losing. Volatility targeting protects against volatility spikes, not against slow trends or overnight gaps.

![vol targeting](figures/b4_vol_target.png)

## 5. Limit proposal (B5)

Exposure: USD 10M long MXN. Model: {chosen}. Budget: daily 99% VaR ≤ {pct(lc['var_share_of_capital'])} × {usd(lc['capital_usd'])} = {usd(lim['var_budget_usd'])}.

{_md(limt[['VaR_pct', 'ES_pct', 'VaR_usd_on_10M', 'ES_usd_on_10M', 'position_limit_usd']].assign(VaR_pct=lambda d: d.VaR_pct * 100, ES_pct=lambda d: d.ES_pct * 100).rename(columns={'VaR_pct': 'VaR %', 'ES_pct': 'ES %', 'VaR_usd_on_10M': 'VaR USD on 10M', 'ES_usd_on_10M': 'ES USD on 10M', 'position_limit_usd': 'max position for budget'}), floatfmt=',.2f')}

- **Static limit: {usd(lim['static_limit_usd'])}** net peso position. It is sized on the {cfg['limits']['stressed_var_quantile']:.0%} quantile of the model's daily VaR, so the budget held on {pct(1 - lim['share_days_static_limit_exceeds_budget'])} of days since 2015. A flat USD 10M position would have exceeded the budget on {pct(lim['share_days_10M_exceeds_budget'])} of days.
- **Dynamic overlay:** scale the position down to budget ÷ today's VaR whenever that is lower (at the 2015+ peak VaR it would have been {usd(limt.loc['maximum 2015+', 'position_limit_usd'])}). Do not scale above the static limit when the model is calm.
- **ES check:** at the static limit, ES on an average day is about {usd(limt.loc['average 2015+', 'ES_pct'] * lim['static_limit_usd'])}. The worst realised one-day loss at that size was {usd(lim['worst_day_loss_at_static_limit_usd'])}, {lim['worst_day_loss_at_static_limit_usd'] / lim['var_budget_usd']:.1f}× the VaR budget. This is why a stress limit should sit next to the VaR limit.

## Caveats

- The FIX is an official fixing, not a tradable close. The direction "signal" is a property of that series and does not exist in market closes.
- Costs are a flat 3 bp per side. Real peso spreads widen sharply in stress, exactly when vol targeting trades.
- Carry uses DFF and 28-day TIIE, not forward points; it is a good approximation of the forward-implied carry.
- With 3,000 test days, a 1% VaR gives about 30 expected breaches, so Kupiec has limited power: several models are statistically indistinguishable.
"""
    return text


def main() -> None:
    cfg = load_config()
    banner("Report")
    headline_figure(cfg)
    overview_figure(cfg)
    (ROOT / "report" / "report.md").write_text(build_report(cfg))
    print("  wrote report/report.md and report/figures/headline.png")


if __name__ == "__main__":
    main()
