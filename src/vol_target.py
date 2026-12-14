"""Stage B4 - volatility targeting on a peso carry trade.

Long MXN against USD, held from FIX t to FIX t+1:
    pnl_t = pos_t * (-r_{t+1}) + pos_t * (-carry_t) - cost * |pos_t - pos_{t-1}|
(carry_t is the long-USD carry, negative, so a long-MXN position earns it).
Fixed size: pos_t = 1. Vol-targeted: pos_t = min(target_daily_vol / sigma_hat_{t+1}, max_leverage),
with sigma_hat from the best volatility model on QLIKE (forecast known at FIX t).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import FIG, PROCESSED, TAB, banner, load_config, load_fx, perf_stats, save_table, shade_stress, style_ax, worst_month


def best_vol_model() -> str:
    ev = pd.read_csv(TAB / "b1_vol_eval_r2.csv", index_col=0)
    return ev.sort_values("QLIKE").index[0]


def carry_strategies(cfg: dict, vol_model: str) -> pd.DataFrame:
    df = load_fx()
    fc = pd.read_parquet(PROCESSED / "vol_forecasts.parquet").xs(vol_model, level="model")
    sig_next = (np.sqrt(fc["sigma2"]) / 100).reindex(df.index).shift(-1)   # forecast for t+1, known at t
    d = pd.DataFrame({"fwd_ret": df["ret"].shift(-1), "carry_long_mxn": -df["carry"], "sig_next": sig_next})
    d = d[d.index >= cfg["periods"]["eval_start"]].dropna()
    vt = cfg["vol_target"]
    target_daily = vt["target_vol_annual"] / np.sqrt(cfg["data"]["trading_days"])
    cost = cfg["backtest"]["cost_bps_per_side"] / 1e4
    d["pos_fixed"] = 1.0
    d["pos_target"] = np.minimum(target_daily / d["sig_next"], vt["max_leverage"])
    for k in ["fixed", "target"]:
        pos = d[f"pos_{k}"]
        d[f"spot_{k}"] = -pos * d["fwd_ret"]
        d[f"carry_{k}"] = pos * d["carry_long_mxn"]
        d[f"cost_{k}"] = -cost * pos.diff().fillna(pos).abs()
        d[f"pnl_{k}"] = d[f"spot_{k}"] + d[f"carry_{k}"] + d[f"cost_{k}"]
    return d


def drawdown_info(d: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for k in ["fixed", "target"]:
        pnl = d[f"pnl_{k}"]
        c = pnl.cumsum()
        end = (c - c.cummax()).idxmin()
        start = c.loc[:end].idxmax()
        m = pnl.groupby(pnl.index.to_period("M")).sum()
        rows[k] = {"dd_start": start.date(), "dd_end": end.date(), "avg_pos_in_dd": d[f"pos_{k}"].loc[start:end].mean(),
                   "ann_vol_in_dd": d["fwd_ret"].loc[start:end].std() * np.sqrt(252), "worst_month": str(m.idxmin())}
    return pd.DataFrame(rows).T


def summary(d: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = {}
    for k, lab in [("fixed", "fixed size (1x)"), ("target", f"vol-targeted ({cfg['vol_target']['target_vol_annual']:.0%})")]:
        pnl = d[f"pnl_{k}"]
        s = perf_stats(pnl)
        s["worst_month"] = worst_month(pnl)
        s["worst_day"] = pnl.min()
        s["carry_ann"] = d[f"carry_{k}"].mean() * 252
        s["spot_ann"] = d[f"spot_{k}"].mean() * 252
        s["cost_ann"] = d[f"cost_{k}"].mean() * 252
        s["avg_leverage"] = d[f"pos_{k}"].mean()
        s["calmar"] = s["ann_return"] / abs(s["max_drawdown"])
        for name, (a, b) in cfg["stress_windows"].items():
            s[f"P&L {name}"] = pnl.loc[a:b].sum()
        rows[lab] = s
    return pd.DataFrame(rows).T


def plot(d: pd.DataFrame, cfg: dict, vol_model: str) -> None:
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    shade_stress(ax, cfg)
    ax.plot(d.index, d.pnl_fixed.cumsum() * 100, color="#7f7f7f", lw=1.3, label="fixed size (1x)")
    ax.plot(d.index, d.pnl_target.cumsum() * 100, color="#d62728", lw=1.3,
            label=f"vol-targeted {cfg['vol_target']['target_vol_annual']:.0%} ({vol_model} σ, cap {cfg['vol_target']['max_leverage']}x)")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("cumulative log P&L, % of capital")
    ax.set_title("Peso carry trade (long MXN vs USD, with carry and 3 bp costs): fixed vs volatility-targeted size")
    style_ax(ax)
    ax.legend(fontsize=8, loc="upper left")
    shade_stress(ax2, cfg, label=False)
    ax2.plot(d.index, d.pos_target, color="#d62728", lw=0.8)
    ax2.axhline(1, color="#7f7f7f", lw=0.8, ls="--")
    ax2.set_ylabel("position (x notional)")
    style_ax(ax2)
    fig.tight_layout()
    fig.savefig(FIG / "b4_vol_target.png", dpi=150)
    plt.close(fig)


def main() -> pd.DataFrame:
    cfg = load_config()
    banner("Stage B4 - volatility targeting on a peso carry trade")
    m = best_vol_model()
    d = carry_strategies(cfg, m)
    d.to_parquet(PROCESSED / "carry_strategies.parquet")
    s = summary(d, cfg)
    save_table(s, "b4_vol_target")
    ddi = drawdown_info(d)
    ddi.to_csv(PROCESSED / "b4_drawdown_info.csv")
    plot(d, cfg, m)
    print(f"  sizing model: {m} (best QLIKE); {len(d)} days {d.index.min().date()} -> {d.index.max().date()}")
    print(s.round(4).T.to_string())
    print(ddi.to_string())
    return s


if __name__ == "__main__":
    main()
