"""Stage A4 - is there an edge? Formal tests, plus shared test statistics.

* exact binomial test of the hit rate vs the hit rate of a direction-blind
  strategy with the same long/short mix (equals the up-day share for an
  always-long strategy); the plain up-day-share version is reported too;
* Diebold-Mariano on daily log loss (model vs naive), HAC variance,
  Harvey-Leybourne-Newbold correction;
* stationary block bootstrap 95% interval of the Sharpe ratio;
* percentile of the Sharpe within random-sign strategies;
* Bonferroni over every model x threshold combination tried.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from arch.bootstrap import StationaryBootstrap
from scipy import stats

from src.backtest import random_strategy_sharpes
from src.common import PROCESSED, RAW, banner, load_config, load_fx, save_table, sharpe
from src.direction import MODELS, P_CLIP


def newey_west_lags(T: int) -> int:
    return int(np.floor(4 * (T / 100) ** (2 / 9)))


def dm_test(loss_model: np.ndarray, loss_bench: np.ndarray, h: int = 1, lags: int | None = None) -> dict:
    """Diebold-Mariano with Newey-West (Bartlett) HAC variance and the
    Harvey-Leybourne-Newbold small-sample correction (t_{T-1} reference).
    d = loss_model - loss_bench; negative statistic = model has lower loss.
    p_less: one-sided p-value for H1 'model better'."""
    d = np.asarray(loss_model, float) - np.asarray(loss_bench, float)
    d = d[np.isfinite(d)]
    T = len(d)
    lags = newey_west_lags(T) if lags is None else lags
    dc = d - d.mean()
    lrv = dc @ dc / T
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (dc[k:] @ dc[:-k]) / T
    dm = d.mean() / np.sqrt(lrv / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = dm * hln
    return {"dm_stat": stat, "p_two": 2 * stats.t.sf(abs(stat), T - 1), "p_less": stats.t.cdf(stat, T - 1),
            "mean_diff": d.mean(), "T": T}


def binom_tests(pos: pd.Series, fwd: pd.Series) -> dict:
    act = pos != 0
    n = int(act.sum())
    if n == 0:
        return {"n_active": 0, "hit_rate": np.nan, "p0_matched": np.nan, "p_binom_matched": np.nan, "p_binom_upshare": np.nan}
    hits = int((np.sign(pos[act]) == np.sign(fwd[act])).sum())
    u = (fwd > 0).mean()                       # up-day share in the evaluation period
    long_share = (pos[act] > 0).mean()
    p0 = long_share * u + (1 - long_share) * (1 - u)
    return {"n_active": n, "hit_rate": hits / n, "up_share": u, "long_share": long_share, "p0_matched": p0,
            "p_binom_matched": stats.binomtest(hits, n, p0, alternative="greater").pvalue,
            "p_binom_upshare": stats.binomtest(hits, n, u, alternative="greater").pvalue}


def bootstrap_sharpe(pnl: np.ndarray, block: int, reps: int, seed: int) -> dict:
    if np.std(pnl) == 0:
        return {"sr_lo": np.nan, "sr_hi": np.nan, "p_boot": np.nan}
    bs = StationaryBootstrap(block, pnl, seed=np.random.default_rng(seed))
    draws = bs.apply(lambda x: np.array([sharpe(x)]), reps).ravel()
    return {"sr_lo": np.quantile(draws, 0.025), "sr_hi": np.quantile(draws, 0.975), "p_boot": float((draws <= 0).mean())}


def circular_shift_pctile(pos: pd.Series, fwd: pd.Series, carry: pd.Series, cost_bps: float, sr: float,
                          n: int, rng: np.random.Generator, min_shift: int = 60) -> float:
    """Null with the model's exact positions (same long/short mix, turnover and
    persistence) but the wrong timing: rotate the position series by a random
    offset. Separates 'right side of the carry' from 'right day'."""
    a, T = pos.values, len(pos)
    out = []
    for k in rng.integers(min_shift, T - min_shift, n):
        p = np.roll(a, k)
        pnl = p * fwd.values + p * carry.values - cost_bps / 1e4 * np.abs(np.diff(p, prepend=0.0))
        out.append(sharpe(pnl))
    return float(np.mean(np.array(out) < sr) * 100)


def pnl_decomposition(pos: pd.Series, fwd: pd.Series, carry: pd.Series, cost_bps: float) -> dict:
    dpos = pos.diff().fillna(pos).abs()
    return {"spot_ann": (pos * fwd).mean() * 252, "carry_ann": (pos * carry).mean() * 252,
            "cost_ann": -(cost_bps / 1e4 * dpos).mean() * 252}


def fix_vs_market(fx: pd.DataFrame, start: str) -> pd.DataFrame:
    """Is next-day predictability a property of the market or of the FIX series?
    Compare lag-1 autocorrelation and a sign(r_t) rule on FIX vs yfinance closes."""
    raw = pd.read_csv(RAW / "yf_ohlc.csv", parse_dates=["date"]).set_index("date")["close"]
    ry = np.log(raw).diff().dropna()
    ry = ry[ry.abs() < 0.08]                     # drop obvious bad ticks
    rows = {}
    for name, r in [("Banxico FIX (midday)", fx["ret"]), ("yfinance MXN=X close", ry)]:
        r = r[r.index >= start]
        pnl = (np.sign(r) * r.shift(-1)).dropna()
        rows[name] = {"n": len(r), "autocorr_lag1": r.autocorr(1), "autocorr_se": 1 / np.sqrt(len(r)),
                      "sign_rule_sharpe_gross": sharpe(pnl.values)}
    return pd.DataFrame(rows).T


def log_loss_series(y: pd.Series, p: pd.Series) -> np.ndarray:
    p = p.clip(P_CLIP, 1 - P_CLIP).values
    return -(y.values * np.log(p) + (1 - y.values) * np.log(1 - p))


def main() -> dict:
    cfg = load_config()
    bc = cfg["backtest"]
    seed = cfg["random_seed"]
    rng = np.random.default_rng(seed)
    pred = pd.read_parquet(PROCESSED / "direction_preds.parquet")
    res = pd.read_pickle(PROCESSED / "backtest_results.pkl")
    c = bc["cost_bps_per_side"]
    thr_grid = cfg["direction"]["threshold_grid"]
    n_tests = len(MODELS) * len(thr_grid)
    alpha_b = bc["alpha"] / n_tests

    banner("Stage A4 - is there an edge?")
    print(f"  combinations tried: {len(MODELS)} models x {len(thr_grid)} thresholds = {n_tests}; "
          f"Bonferroni alpha = {bc['alpha']}/{n_tests} = {alpha_b:.4f}")

    ll_naive = log_loss_series(pred.y, pred.p_naive)
    dm = {m: dm_test(log_loss_series(pred.y, pred[f"p_{m}"]), ll_naive) for m in MODELS if m != "naive"}
    dm_tab = pd.DataFrame(dm).T
    dm_tab.index.name = "model_vs_naive"
    save_table(dm_tab, "a4_dm_logloss")
    print("  Diebold-Mariano, daily log loss vs naive (negative stat = model better):")
    print(dm_tab.round(4).to_string())

    rows = []
    for m in MODELS:
        for thr in thr_grid:
            pos = res["pos"][(m, thr)]
            pnl = res["pnl"][(m, thr, c)]
            b = binom_tests(pos, pred.fwd_ret)
            active = pos.abs().sum() > 0
            sr = sharpe(pnl.values) if active else np.nan
            boot = bootstrap_sharpe(pnl.values, bc["block_length"], bc["n_bootstrap"], seed) if active else {
                "sr_lo": np.nan, "sr_hi": np.nan, "p_boot": np.nan}
            if active:
                rs, rturn = random_strategy_sharpes(pos, pred.fwd_ret, pred.carry, c, bc["n_random_strategies"], rng)
                pct = float(np.nanmean(rs < sr) * 100)
            else:
                pct, rturn = np.nan, np.nan
            dmp = dm[m]["p_less"] if m in dm else np.nan
            # robustness diagnostics (reported, not used to pick anything)
            dec = pnl_decomposition(pos, pred.fwd_ret, pred.carry, c)
            circ = circular_shift_pctile(pos, pred.fwd_ret, pred.carry, c, sr, bc["n_random_strategies"], rng) if active else np.nan
            fwd_lag = pred.fwd_ret.shift(-1)          # enter one FIX later: hold t+1 -> t+2
            pnl_lag = (pos * fwd_lag + pos * pred.carry - c / 1e4 * pos.diff().fillna(pos).abs()).dropna()
            sr_lag = sharpe(pnl_lag.values) if active else np.nan
            edge = (active and boot["p_boot"] < alpha_b and b["p_binom_matched"] < alpha_b
                    and (m == "naive" or dmp < alpha_b))
            if m == "naive":
                verdict = "benchmark (flat)" if not active else ("edge" if edge else "no evidence of edge (benchmark)")
            else:
                verdict = "edge" if edge else ("no trades" if not active else "no evidence of edge")
            rows.append({"model": m, "threshold": thr, "sharpe_3bp": sr, "sharpe_ci95_lo": boot["sr_lo"],
                         "sharpe_ci95_hi": boot["sr_hi"], "p_sharpe_le0": boot["p_boot"],
                         "random_pctile": pct, "turnover_ann": res["pos"][(m, thr)].diff().abs().mean() * 252,
                         "random_turnover_ann": rturn,
                         "hit_rate": b["hit_rate"], "p0_matched": b.get("p0_matched"), "p_binom_matched": b["p_binom_matched"],
                         "p_binom_upshare": b["p_binom_upshare"], "dm_p_less": dmp,
                         **dec, "circular_shift_pctile": circ, "sharpe_exec_lag1d": sr_lag, "verdict": verdict})
    concl = pd.DataFrame(rows).set_index(["model", "threshold"])
    save_table(concl, "a4_conclusion")
    pd.Series({"n_tests": n_tests, "alpha_bonferroni": alpha_b, "up_share_eval": (pred.fwd_ret > 0).mean()}).to_csv(
        PROCESSED / "a4_meta.csv")
    fvm = fix_vs_market(load_fx(), cfg["periods"]["eval_start"])
    save_table(fvm, "a4_fix_vs_market")
    print("  where does next-day predictability come from? (2015+)")
    print(fvm.round(4).to_string())
    print("\n  robustness (3 bp): P&L decomposition, timing null, one-day execution lag")
    print(concl[["spot_ann", "carry_ann", "cost_ann", "sharpe_3bp", "circular_shift_pctile", "sharpe_exec_lag1d"]].round(4).to_string())
    print("\n  conclusion table (cost 3 bp/side):")
    print(concl[["sharpe_3bp", "sharpe_ci95_lo", "sharpe_ci95_hi", "random_pctile", "hit_rate", "p0_matched",
                 "p_binom_matched", "p_binom_upshare", "dm_p_less", "verdict"]].round(4).to_string())
    return {"conclusion": concl, "dm": dm_tab, "alpha_b": alpha_b}


if __name__ == "__main__":
    main()
