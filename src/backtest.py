"""Stage A3 - cost-aware backtest of the direction signals.

position_t in {-1, 0, +1} (long USD = +1) is decided at the FIX of day t and
held to t+1:
    pnl_t = pos_t * r_{t+1} + pos_t * carry_t - cost * |pos_t - pos_{t-1}|
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import FIG, PROCESSED, banner, load_config, perf_stats, save_table, shade_stress, sharpe, style_ax
from src.direction import MODELS


def positions(p: pd.Series, thr: float) -> pd.Series:
    return pd.Series(np.where(p > 0.5 + thr, 1.0, np.where(p < 0.5 - thr, -1.0, 0.0)), index=p.index)


def strategy_pnl(pos: pd.Series, fwd_ret: pd.Series, carry: pd.Series, cost_bps: float) -> pd.Series:
    dpos = pos.diff().fillna(pos)  # entering from flat on the first day also pays
    return pos * fwd_ret + pos * carry - cost_bps / 1e4 * dpos.abs()


def random_sign_positions(pos: pd.Series, n: int, rng: np.random.Generator) -> np.ndarray:
    """Random-direction strategies with the model's exposure profile |pos_t| and,
    in expectation, the model's turnover: the sign follows a Markov chain that
    flips with probability q = (model sign flips between consecutive active
    days) / (number of consecutive active pairs)."""
    a = pos.values
    act = a != 0
    pairs = act[1:] & act[:-1]
    flips = (np.sign(a[1:]) != np.sign(a[:-1])) & pairs
    q = flips.sum() / pairs.sum() if pairs.sum() else 0.0
    T = len(a)
    flip_draw = rng.random((n, T)) < q
    flip_draw[:, 0] = False
    start = rng.choice([-1.0, 1.0], size=(n, 1))
    sign = start * np.where(np.cumsum(flip_draw, axis=1) % 2 == 0, 1.0, -1.0)
    return sign * np.abs(a)[None, :]


def random_strategy_sharpes(pos, fwd_ret, carry, cost_bps, n, rng) -> tuple[np.ndarray, float]:
    P = random_sign_positions(pos, n, rng)
    dP = np.abs(np.diff(P, axis=1, prepend=0.0))
    pnl = P * fwd_ret.values + P * carry.values - cost_bps / 1e4 * dP
    sd = pnl.std(axis=1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sr = pnl.mean(axis=1) / sd * np.sqrt(252)
    return sr, dP.mean() * 252


def run_backtests(pred: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    bc, thr_grid = cfg["backtest"], cfg["direction"]["threshold_grid"]
    rows, store = [], {}
    fwd, carry = pred["fwd_ret"], pred["carry"]
    strategies = {}
    for m in MODELS:
        for thr in thr_grid:
            strategies[(m, thr)] = positions(pred[f"p_{m}"], thr)
    strategies[("buy_hold_long_usd", np.nan)] = pd.Series(1.0, index=pred.index)
    strategies[("flat", np.nan)] = pd.Series(0.0, index=pred.index)
    for (name, thr), pos in strategies.items():
        for c in bc["cost_grid_bps"]:
            pnl = strategy_pnl(pos, fwd, carry, c)
            s = perf_stats(pnl, pos, fwd)
            if pos.abs().sum() == 0:
                s["sharpe"] = np.nan
            rows.append({"strategy": name, "threshold": thr, "cost_bps": c, **s})
            store[(name, thr, c)] = pnl
    tab = pd.DataFrame(rows).set_index(["strategy", "threshold", "cost_bps"])
    return tab, {"pnl": store, "pos": strategies}


def plot_cum_pnl(pred, res, cfg, rand_band) -> None:
    thr, c = cfg["direction"]["signal_threshold"], cfg["backtest"]["cost_bps_per_side"]
    fig, ax = plt.subplots(figsize=(11, 5))
    shade_stress(ax, cfg)
    lo, hi = rand_band
    ax.fill_between(lo.index, lo.values * 100, hi.values * 100, color="grey", alpha=0.2,
                    label="random-sign strategies, 5-95% (logit exposure)")
    colors = {"naive": "#7f7f7f", "logit": "#1f77b4", "lgbm": "#d62728"}
    for m in MODELS:
        pnl = res["pnl"][(m, thr, c)]
        ax.plot(pnl.index, pnl.cumsum() * 100, color=colors[m], lw=1.4, label=f"{m} (thr {thr})")
    bh = res["pnl"][("buy_hold_long_usd", np.nan, c)]
    ax.plot(bh.index, bh.cumsum() * 100, color="black", lw=1.2, ls="--", label="buy & hold long USD (with carry)")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title(f"Direction signals: cumulative P&L after {c} bp/side costs and carry (2015+)")
    ax.set_ylabel("cumulative log P&L, % of notional")
    style_ax(ax)
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "a3_cum_pnl.png", dpi=150)
    plt.close(fig)


def main() -> dict:
    cfg = load_config()
    rng = np.random.default_rng(cfg["random_seed"])
    pred = pd.read_parquet(PROCESSED / "direction_preds.parquet")
    banner("Stage A3 - backtest (costs + carry)")
    tab, res = run_backtests(pred, cfg)
    save_table(tab, "a3_backtest_cost_grid")

    # random band for the chart: cumulative P&L quantiles of random-sign strategies (logit exposure)
    thr, c = cfg["direction"]["signal_threshold"], cfg["backtest"]["cost_bps_per_side"]
    pos = res["pos"][("logit", thr)]
    P = random_sign_positions(pos, 1000, rng)
    dP = np.abs(np.diff(P, axis=1, prepend=0.0))
    cum = np.cumsum(P * pred.fwd_ret.values + P * pred.carry.values - c / 1e4 * dP, axis=1)
    band = (pd.Series(np.quantile(cum, 0.05, axis=0), index=pred.index),
            pd.Series(np.quantile(cum, 0.95, axis=0), index=pred.index))
    plot_cum_pnl(pred, res, cfg, band)

    show = tab.xs(c, level="cost_bps")[["ann_return", "ann_vol", "sharpe", "max_drawdown", "turnover_ann", "hit_rate", "active_share"]]
    print(f"  results at {c} bp/side (eval {pred.index.min().date()} -> {pred.index.max().date()}, {len(pred)} days):")
    print(show.round(4).to_string())
    print("\n  Sharpe by cost (primary threshold):")
    sh = tab["sharpe"].unstack("cost_bps")
    print(sh.loc[[(m, thr) for m in MODELS] + [("buy_hold_long_usd", np.nan)]].round(3).to_string())
    pd.to_pickle(res, PROCESSED / "backtest_results.pkl")
    return {"table": tab}


if __name__ == "__main__":
    main()
