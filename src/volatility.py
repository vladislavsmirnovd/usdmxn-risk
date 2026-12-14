"""Stage B1 - next-day variance forecasts from five models.

Conventions
* x_t = 100 * r_t (percent). A forecast row is indexed by its TARGET date j:
  sigma2[j] is the variance forecast for x_j made at the FIX of day j-1 with
  data x_1..x_{j-1} only.
* Rolling window of W = 1000 returns, refit every 20 target days from the
  first 2015 target. Between refits parameters stay fixed and the filters
  (GARCH recursion, EWMA, HAR regressors, LightGBM features) roll forward.
* Each model also stores, per refit, what VaR needs: mean mu, Student-t
  degrees of freedom nu (fitted on its own standardised residuals) and the
  empirical 1%/99% quantiles and tail means of those residuals (for FHS).
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from scipy import optimize, stats

from src.common import FIG, PROCESSED, banner, load_config, load_fx, save_table, shade_stress, style_ax
from src.tests_stats import dm_test, newey_west_lags

VOL_MODELS = ["EWMA", "GARCH", "GJR-GARCH", "HAR", "LightGBM"]


# ---------------------------------------------------------------- helpers

def std_t_nll(nu: float, z: np.ndarray) -> float:
    s = np.sqrt((nu - 2) / nu)
    return -np.sum(stats.t.logpdf(z / s, nu) - np.log(s))


def fit_std_t_nu(z: np.ndarray) -> float:
    """MLE of nu for a unit-variance Student-t (z already standardised)."""
    z = z[np.isfinite(z)]
    res = optimize.minimize_scalar(std_t_nll, bounds=(2.05, 200.0), args=(z,), method="bounded")
    return float(res.x)


def tail_stats(z: np.ndarray, p: float) -> dict:
    z = z[np.isfinite(z)]
    q_lo, q_hi = np.quantile(z, p), np.quantile(z, 1 - p)
    return {"zq_lo": q_lo, "zes_lo": z[z <= q_lo].mean(), "zq_hi": q_hi, "zes_hi": z[z >= q_hi].mean()}


def refit_blocks(n: int, j0: int, step: int) -> list[tuple[int, int]]:
    return [(js, min(js + step, n)) for js in range(j0, n, step)]


def _block_frame(idx, js, je, mu, sig2, z, nu, p) -> pd.DataFrame:
    out = pd.DataFrame({"mu": mu, "sigma2": sig2, "nu": nu}, index=idx[js:je])
    for k, v in tail_stats(z, p).items():
        out[k] = v
    return out


# ---------------------------------------------------------------- models

def ewma_variance(x: np.ndarray, lam: float, init: int) -> np.ndarray:
    """s2[j] = forecast for x_j using x_..j-1 (RiskMetrics, zero mean)."""
    s2 = np.full(len(x), np.nan)
    s2[1] = np.mean(x[1:init + 1] ** 2)  # warm-up only; irrelevant after a few hundred days
    for j in range(2, len(x)):
        s2[j] = lam * s2[j - 1] + (1 - lam) * x[j - 1] ** 2
    return s2


def run_ewma(x, idx, blocks, W, p, lam, init):
    s2 = ewma_variance(x, lam, init)
    out = []
    for js, je in blocks:
        w = slice(js - W, js)
        mu = x[w].mean()
        z = (x[w] - mu) / np.sqrt(s2[w])
        out.append(_block_frame(idx, js, je, mu, s2[js:je], z, fit_std_t_nu(z), p))
    return pd.concat(out), s2


def run_garch(x, idx, blocks, W, p, asym: bool):
    """GARCH(1,1)-t or GJR-GARCH(1,1,1)-t, constant mean. The GJR model is fitted
    to -x so that its asymmetry term fires on peso SELL-OFFS (x > 0): gamma > 0
    then means 'a peso sell-off raises next-day variance more than a rally'."""
    out, params = [], []
    sgn = -1.0 if asym else 1.0
    for js, je in blocks:
        seg = sgn * x[js - W: je - 1]                # data up to the last origin je-2
        am = arch_model(seg, mean="Constant", vol="GARCH", p=1, o=1 if asym else 0, q=1, dist="t", rescale=False)
        res = am.fit(last_obs=W, disp="off", show_warning=False, options={"maxiter": 500})
        fc = res.forecast(horizon=1, start=W - 1, reindex=False)
        sig2 = fc.variance.values[:, 0]
        z = sgn * np.asarray(res.std_resid)[:W]
        mu = sgn * res.params["mu"]
        out.append(_block_frame(idx, js, je, mu, sig2, z, res.params["nu"], p))
        params.append({"date": idx[js], **res.params.to_dict(), "converged": res.convergence_flag == 0})
    return pd.concat(out), pd.DataFrame(params).set_index("date")


def har_design(x: np.ndarray) -> np.ndarray:
    """Row o: [1, x_o^2, mean x^2 over o-4..o, mean x^2 over o-21..o] (origin o)."""
    s = pd.Series(x ** 2)
    return np.column_stack([np.ones(len(x)), s.values, s.rolling(5).mean().values, s.rolling(22).mean().values])


def run_har(x, idx, blocks, W, p, floor_frac):
    X = har_design(x)
    y_next = np.append(x[1:] ** 2, np.nan)            # target of origin o is x_{o+1}^2
    out, coefs, n_floor = [], [], 0
    for js, je in blocks:
        o_tr = np.arange(js - W - 1, js - 1)           # targets js-W .. js-1
        beta, *_ = np.linalg.lstsq(X[o_tr], y_next[o_tr], rcond=None)
        floor = floor_frac * np.mean(x[js - W: js] ** 2)
        fit_in = np.maximum(X[o_tr] @ beta, floor)
        fc = X[js - 1: je - 1] @ beta
        n_floor += int((fc < floor).sum())
        fc = np.maximum(fc, floor)
        mu = x[js - W: js].mean()
        z = (x[js - W: js] - mu) / np.sqrt(fit_in)
        out.append(_block_frame(idx, js, je, mu, fc, z, fit_std_t_nu(z), p))
        coefs.append({"date": idx[js], "b0": beta[0], "b_d": beta[1], "b_w": beta[2], "b_m": beta[3]})
    return pd.concat(out), pd.DataFrame(coefs).set_index("date"), n_floor


def lgbm_vol_features(x: np.ndarray, ewma_s2: np.ndarray, vix_l1: np.ndarray, eps: float) -> pd.DataFrame:
    """Features at origin o (known at the FIX of day o). VIX is already lagged (dated o-1)."""
    ly = pd.Series(np.log(x ** 2 + eps))
    f = pd.DataFrame({f"log_r2_lag{k}": ly.shift(k).values for k in range(5)})
    s = pd.Series(x ** 2)
    f["log_rv5"] = np.log(s.rolling(5).mean().values + eps)
    f["log_rv22"] = np.log(s.rolling(22).mean().values + eps)
    f["log_ewma"] = np.log(np.append(ewma_s2[1:], np.nan))   # EWMA forecast for o+1, made at o
    f["vix"] = vix_l1
    return f


def run_lgbm_vol(x, idx, blocks, W, p, eps, ewma_s2, vix_l1, lp: dict, seed: int):
    F = lgbm_vol_features(x, ewma_s2, vix_l1, eps)
    y_next = np.append(np.log(x[1:] ** 2 + eps), np.nan)
    base = dict(objective="regression", num_leaves=lp["num_leaves"], learning_rate=lp["learning_rate"],
                min_child_samples=lp["min_child_samples"], subsample=lp["subsample"], subsample_freq=lp["subsample_freq"],
                colsample_bytree=lp["colsample_bytree"], random_state=seed, deterministic=True,
                force_row_wise=True, n_jobs=1, verbose=-1)
    out, info = [], []
    for js, je in blocks:
        o_tr = np.arange(js - W - 1, js - 1)
        Xtr, ytr = F.iloc[o_tr], y_next[o_tr]
        cut = int(len(o_tr) * (1 - lp["early_stopping_frac"]))
        m1 = lgb.LGBMRegressor(n_estimators=lp["n_estimators"], **base)
        m1.fit(Xtr.iloc[:cut], ytr[:cut], eval_X=Xtr.iloc[cut:], eval_y=ytr[cut:],
               callbacks=[lgb.early_stopping(lp["early_stopping_rounds"], verbose=False)])
        n_best = max(int(m1.best_iteration_ or lp["n_estimators"]), 10)
        # Duan smearing factor from the held-out 20% (out-of-sample residuals)
        smear = float(np.mean(np.exp(ytr[cut:] - m1.predict(Xtr.iloc[cut:], num_iteration=n_best))))
        m2 = lgb.LGBMRegressor(n_estimators=n_best, **base).fit(Xtr, ytr)
        floor = 0.05 * np.mean(x[js - W: js] ** 2)
        fc = np.maximum(np.exp(m2.predict(F.iloc[js - 1: je - 1])) * smear - eps, floor)
        fit_in = np.maximum(np.exp(m2.predict(Xtr)) * smear - eps, floor)
        mu = x[js - W: js].mean()
        z = (x[js - W: js] - mu) / np.sqrt(fit_in)
        out.append(_block_frame(idx, js, je, mu, fc, z, fit_std_t_nu(z), p))
        info.append({"date": idx[js], "rounds": n_best, "smearing": smear})
    return pd.concat(out), pd.DataFrame(info).set_index("date")


# ---------------------------------------------------------------- evaluation

def qlike(proxy: np.ndarray, h: np.ndarray) -> np.ndarray:
    ratio = proxy / h
    return ratio - np.log(ratio) - 1


def parkinson_proxy(df: pd.DataFrame, max_range: float) -> pd.Series:
    hl = np.log(df["yf_high"] / df["yf_low"])
    ok = (hl > 0) & (hl <= max_range)
    return (1e4 * hl ** 2 / (4 * np.log(2))).where(ok)


def evaluate(fc: dict[str, pd.DataFrame], proxy: pd.Series, name: str) -> pd.DataFrame:
    proxy = proxy.dropna()
    proxy = proxy[proxy > 0]
    common = proxy.index
    for m in fc:
        common = common.intersection(fc[m].index)
    p = proxy.loc[common].values
    base = qlike(p, fc["GARCH"].loc[common, "sigma2"].values)
    rows = {}
    for m, f in fc.items():
        h = f.loc[common, "sigma2"].values
        ql = qlike(p, h)
        dm = dm_test(ql, base) if m != "GARCH" else {"dm_stat": np.nan, "p_two": np.nan}
        mz = sm.OLS(p, sm.add_constant(h)).fit(cov_type="HAC", cov_kwds={"maxlags": newey_west_lags(len(p))})
        wald = mz.wald_test((np.eye(2), np.array([0.0, 1.0])), scalar=True)
        rows[m] = {"QLIKE": ql.mean(), "MSE": np.mean((p - h) ** 2), "DM_vs_GARCH": dm["dm_stat"],
                   "DM_p_two": dm["p_two"], "MZ_a": mz.params[0], "MZ_b": mz.params[1], "MZ_R2": mz.rsquared,
                   "MZ_p(a=0,b=1)": float(wald.pvalue), "n": len(p)}
    t = pd.DataFrame(rows).T.sort_values("QLIKE")
    t.insert(0, "rank", range(1, len(t) + 1))
    t.index.name = f"model ({name})"
    return t


def plot_best_two(df, fc, best2, cfg) -> None:
    x = 100 * df["ret"]
    fig = plt.figure(figsize=(12, 7.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1])
    ax = fig.add_subplot(gs[0, :])
    start = fc[best2[0]].index.min()
    ax.bar(x[x.index >= start].index, x[x.index >= start].abs(), width=1.5, color="#bbbbbb", label="|daily return|")
    shade_stress(ax, cfg)
    cols = ["#d62728", "#1f77b4"]
    for m, c in zip(best2, cols):
        ax.plot(fc[m].index, np.sqrt(fc[m]["sigma2"]), color=c, lw=1.0, label=f"{m} forecast σ")
    ax.set_ylabel("% per day")
    ax.set_title("Next-day volatility forecasts (best two by QLIKE) vs absolute FIX returns")
    style_ax(ax)
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    for i, (name, (a, b)) in enumerate(cfg["stress_windows"].items()):
        a, b = pd.Timestamp(a) - pd.Timedelta(days=45), pd.Timestamp(b) + pd.Timedelta(days=45)
        axz = fig.add_subplot(gs[1, i])
        xs = x[(x.index >= a) & (x.index <= b)]
        axz.bar(xs.index, xs.abs(), width=0.8, color="#bbbbbb")
        lo, hi = cfg["stress_windows"][name]
        axz.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color="#f4a582", alpha=0.35, lw=0)
        for m, c in zip(best2, cols):
            f = fc[m][(fc[m].index >= a) & (fc[m].index <= b)]
            axz.plot(f.index, np.sqrt(f["sigma2"]), color=c, lw=1.2)
        axz.set_title(name, fontsize=9)
        axz.tick_params(axis="x", labelsize=7, rotation=30)
        style_ax(axz)
    fig.tight_layout()
    fig.savefig(FIG / "b1_vol_forecasts.png", dpi=150)
    plt.close(fig)


def main() -> dict:
    warnings.filterwarnings("ignore")
    cfg = load_config()
    vc, p = cfg["vol"], 1 - cfg["var"]["var_level"]
    df = load_fx()
    x = 100 * df["ret"].values
    idx = df.index
    W, step = vc["vol_window_days"], vc["refit_every_days"]
    j0 = int(np.searchsorted(idx, pd.Timestamp(cfg["periods"]["eval_start"])))
    blocks = refit_blocks(len(x), j0, step)

    banner("Stage B1 - volatility forecasts")
    print(f"  targets {idx[j0].date()} -> {idx[-1].date()} ({len(x) - j0} days), window {W}, "
          f"{len(blocks)} refits every {step} days")
    fc = {}
    fc["EWMA"], ewma_s2 = run_ewma(x, idx, blocks, W, p, vc["ewma_lambda"], vc["ewma_init_days"])
    fc["GARCH"], g_par = run_garch(x, idx, blocks, W, p, asym=False)
    fc["GJR-GARCH"], gjr_par = run_garch(x, idx, blocks, W, p, asym=True)
    fc["HAR"], har_coef, n_floor = run_har(x, idx, blocks, W, p, vc["har_floor_frac"])
    fc["LightGBM"], lgb_info = run_lgbm_vol(x, idx, blocks, W, p, vc["lgbm_log_eps"], ewma_s2,
                                            df["vix_l1"].values, cfg["direction"]["lgbm"], cfg["random_seed"])
    print(f"  GARCH converged {g_par.converged.mean():.0%}, mean alpha+beta {(g_par['alpha[1]'] + g_par['beta[1]']).mean():.3f}, "
          f"mean nu {g_par.nu.mean():.1f}")
    print(f"  GJR (fit on -r): gamma > 0 in {(gjr_par['gamma[1]'] > 0).mean():.0%} of refits, mean gamma "
          f"{gjr_par['gamma[1]'].mean():.3f}; HAR floored {n_floor} forecasts; LightGBM mean rounds "
          f"{lgb_info.rounds.mean():.0f}, mean smearing {lgb_info.smearing.mean():.2f}")

    # asymmetry sign check on the full 2010-2014 + window sample, both orientations
    asym_rows = {}
    for lab, s in [("fit on r (USD/MXN return)", x[1:]), ("fit on -r (long-MXN return)", -x[1:])]:
        r_ = arch_model(s, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False).fit(disp="off")
        asym_rows[lab] = {k: r_.params[k] for k in ["omega", "alpha[1]", "gamma[1]", "beta[1]", "nu"]} | {
            "gamma_tstat": r_.tvalues["gamma[1]"]}
    asym = pd.DataFrame(asym_rows).T
    save_table(asym, "b1_gjr_asymmetry_full_sample")
    print("  GJR asymmetry check, full sample:")
    print(asym.round(4).to_string())

    long = pd.concat({m: f for m, f in fc.items()}, names=["model", "date"])
    long.to_parquet(PROCESSED / "vol_forecasts.parquet")
    pd.concat({"GARCH": g_par, "GJR-GARCH": gjr_par}, names=["model", "date"]).to_csv(PROCESSED / "garch_params.csv")

    r2 = pd.Series(x ** 2, index=idx)
    ev = evaluate(fc, r2, "proxy r^2")
    ev_pk = evaluate(fc, parkinson_proxy(df, vc["parkinson_max_logrange"]), "proxy Parkinson")
    save_table(ev, "b1_vol_eval_r2")
    save_table(ev_pk, "b1_vol_eval_parkinson")
    print("\n  evaluation vs r^2 proxy (QLIKE: lower is better; DM < 0 = better than GARCH):")
    print(ev.round(4).to_string())
    print("\n  robustness: Parkinson range proxy from yfinance high/low (different 24h window than FIX):")
    print(ev_pk[["rank", "QLIKE", "DM_vs_GARCH", "DM_p_two", "MZ_b", "MZ_R2", "n"]].round(4).to_string())

    best2 = list(ev.index[:2])
    plot_best_two(df, fc, best2, cfg)
    return {"eval": ev, "eval_pk": ev_pk, "best": best2}


if __name__ == "__main__":
    main()
