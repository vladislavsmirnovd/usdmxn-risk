"""Stage B3 - VaR backtests: Kupiec POF, Christoffersen independence and
conditional coverage, Basel traffic light, stress-window breaches.

Model choice rule (fixed before looking at results):
  1. candidates must pass Kupiec and conditional coverage at 5% for the
     long-MXN exposure (the relevant tail) and show no red 250-day window;
  2. prefer candidates that also pass both tests for the long-USD exposure;
  3. among those, pick the LOWEST average VaR - a model that passes only by
     being very conservative is not a winner.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from src.common import FIG, PROCESSED, banner, load_config, save_table, shade_stress, style_ax


def kupiec_pof(breaches: np.ndarray, p: float) -> tuple[float, float]:
    """LR_POF = -2 ln[(1-p)^(T-x) p^x] + 2 ln[(1-pi)^(T-x) pi^x], pi = x/T ~ chi2(1)."""
    b = np.asarray(breaches, int)
    T, x = len(b), int(b.sum())
    pi = x / T
    lr = -2 * (xlogy(T - x, 1 - p) + xlogy(x, p)) + 2 * (xlogy(T - x, 1 - pi) + xlogy(x, pi))
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen(breaches: np.ndarray, p: float) -> dict:
    """Independence (first-order Markov) and conditional coverage tests."""
    b = np.asarray(breaches, int)
    prev, cur = b[:-1], b[1:]
    n00 = int(((prev == 0) & (cur == 0)).sum()); n01 = int(((prev == 0) & (cur == 1)).sum())
    n10 = int(((prev == 1) & (cur == 0)).sum()); n11 = int(((prev == 1) & (cur == 1)).sum())
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    l0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    l1 = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    lr_ind = float(-2 * (l0 - l1))
    lr_pof, _ = kupiec_pof(b, p)
    lr_cc = lr_pof + lr_ind
    return {"n11": n11, "LR_ind": lr_ind, "p_ind": float(stats.chi2.sf(lr_ind, 1)),
            "LR_cc": lr_cc, "p_cc": float(stats.chi2.sf(lr_cc, 2))}


def traffic_light(breaches: pd.Series, window: int, green_max: int, yellow_max: int) -> dict:
    counts = breaches.rolling(window).sum().dropna()
    return {"green": float((counts <= green_max).mean()),
            "yellow": float(((counts > green_max) & (counts <= yellow_max)).mean()),
            "red": float((counts > yellow_max).mean()), "max_250d_breaches": int(counts.max())}


def backtest_table(v: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    p = 1 - cfg["var"]["var_level"]
    vc = cfg["var"]
    rows = []
    for (model, expo), g in v.groupby(["model", "exposure"]):
        g = g.set_index("date").sort_index()
        b = g["breach"]
        lr, pk = kupiec_pof(b.values, p)
        ch = christoffersen(b.values, p)
        tl = traffic_light(b, vc["traffic_light_window"], vc["green_max"], vc["yellow_max"])
        br = g[g.breach == 1]
        row = {"model": model, "exposure": expo, "T": len(b), "breaches": int(b.sum()), "expected": len(b) * p,
               "breach_rate": b.mean(), "LR_pof": lr, "p_kupiec": pk, "p_christoffersen_ind": ch["p_ind"],
               "p_cond_coverage": ch["p_cc"], "breach_clusters_n11": ch["n11"],
               "tl_green": tl["green"], "tl_yellow": tl["yellow"], "tl_red": tl["red"],
               "max_250d_breaches": tl["max_250d_breaches"], "avg_VaR": g["var"].mean(), "avg_ES": g["es"].mean(),
               "ES_ratio": br["loss"].mean() / br["es"].mean() if len(br) else np.nan}
        for name, (a, z) in cfg["stress_windows"].items():
            w = g.loc[a:z]
            row[f"stress: {name}"] = f"{int(w.breach.sum())}/{len(w)}"
        rows.append(row)
    return pd.DataFrame(rows).set_index(["exposure", "model"]).sort_index()


def choose_model(t: pd.DataFrame, alpha: float = 0.05) -> tuple[str, pd.DataFrame]:
    def passes(expo):
        s = t.xs(expo, level="exposure")
        return (s.p_kupiec > alpha) & (s.p_cond_coverage > alpha) & (s.tl_red == 0)
    mxn, usd = passes("long MXN"), passes("long USD")
    both = mxn & usd.reindex(mxn.index, fill_value=False)
    cand = both[both].index if both.any() else mxn[mxn].index
    s = t.xs("long MXN", level="exposure").loc[cand].sort_values("avg_VaR")
    return (s.index[0] if len(s) else None), pd.DataFrame({"passes_long_MXN": mxn, "passes_long_USD": usd})


def plot_var(v: pd.DataFrame, model: str, cfg: dict) -> None:
    g = v[v.model == model].pivot(index="date", columns="exposure", values=["var", "loss", "breach"])
    x = g[("loss", "long MXN")]                       # = 100 * r
    fig, ax = plt.subplots(figsize=(12, 5))
    shade_stress(ax, cfg)
    ax.bar(x.index, x.values, width=1.5, color="#9e9e9e", label="daily USD/MXN return (+ = peso weaker)")
    ax.plot(g.index, g[("var", "long MXN")], color="#d62728", lw=0.9, label="99% VaR long MXN")
    ax.plot(g.index, -g[("var", "long USD")], color="#1f77b4", lw=0.9, label="99% VaR long USD (shown negative)")
    bm, bu = g[("breach", "long MXN")] == 1, g[("breach", "long USD")] == 1
    ax.scatter(x.index[bm], x[bm], color="#d62728", s=14, zorder=3, label=f"breach long MXN ({bm.sum()})")
    ax.scatter(x.index[bu], x[bu], color="#1f77b4", s=14, zorder=3, label=f"breach long USD ({bu.sum()})")
    ax.set_ylabel("% per day")
    ax.set_title(f"Chosen model: {model} — one-day 99% VaR vs realised returns")
    style_ax(ax)
    ax.legend(fontsize=8, ncol=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "b3_var_breaches.png", dpi=150)
    plt.close(fig)


def main() -> dict:
    cfg = load_config()
    v = pd.read_parquet(PROCESSED / "var_es.parquet")
    banner("Stage B3 - VaR backtests")
    t = backtest_table(v, cfg)
    save_table(t, "b3_var_backtest")
    chosen, pass_tab = choose_model(t)
    save_table(pass_tab, "b3_var_pass_flags")
    (PROCESSED / "chosen_var_model.txt").write_text(str(chosen))
    cols = ["breaches", "expected", "breach_rate", "p_kupiec", "p_christoffersen_ind", "p_cond_coverage",
            "tl_green", "tl_yellow", "tl_red", "avg_VaR", "avg_ES", "ES_ratio"]
    print(t[cols].round(4).to_string())
    print("\n  breaches inside stress windows (breaches/days):")
    print(t[[c for c in t.columns if c.startswith("stress")]].to_string())
    print(f"\n  chosen VaR model (rule in module docstring): {chosen}")
    if chosen:
        plot_var(v, chosen, cfg)
    return {"table": t, "chosen": chosen}


if __name__ == "__main__":
    main()
