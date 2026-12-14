"""Stage B5 - turn the chosen VaR model into money and a position limit.

Exposure: an illustrative USD 10M peso position (long MXN against USD; the
long-MXN tail is the one that loses in a peso sell-off).
Rule: daily 99% VaR must stay below `var_share_of_capital` x capital.
* static limit  = VaR budget / VaR% at the `stressed_var_quantile` of the
  model's daily VaR history - a limit that holds in most regimes without being
  resized every day;
* dynamic limit = VaR budget / today's VaR% - what the model allows today.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import PROCESSED, banner, load_config, save_table


def limit_table(v: pd.DataFrame, model: str, cfg: dict, expo: str = "long MXN") -> pd.DataFrame:
    lc = cfg["limits"]
    g = v[(v.model == model) & (v.exposure == expo)].set_index("date").sort_index()
    N = lc["exposure_usd"]
    budget = lc["capital_usd"] * lc["var_share_of_capital"]
    q = lc["stressed_var_quantile"]
    var_pct, es_pct = g["var"] / 100, g["es"] / 100
    rows = {
        "latest": (var_pct.iloc[-1], es_pct.iloc[-1]),
        "average 2015+": (var_pct.mean(), es_pct.mean()),
        "median 2015+": (var_pct.median(), es_pct.median()),
        f"{q:.0%} quantile 2015+": (var_pct.quantile(q), es_pct.quantile(q)),
        "maximum 2015+": (var_pct.max(), es_pct.max()),
    }
    for name, (a, b) in cfg["stress_windows"].items():
        w = g.loc[a:b]
        rows[f"max in {name}"] = (w["var"].max() / 100, w["es"].max() / 100)
    t = pd.DataFrame(rows, index=["VaR_pct", "ES_pct"]).T
    t["VaR_usd_on_10M"] = t["VaR_pct"] * N
    t["ES_usd_on_10M"] = t["ES_pct"] * N
    t["position_limit_usd"] = budget / t["VaR_pct"]
    t.index.name = f"{model}, {expo}, as of {g.index[-1].date()}"
    return t


def limit_summary(v: pd.DataFrame, model: str, cfg: dict) -> dict:
    lc = cfg["limits"]
    g = v[(v.model == model) & (v.exposure == "long MXN")].set_index("date").sort_index()
    budget = lc["capital_usd"] * lc["var_share_of_capital"]
    stressed = g["var"].quantile(lc["stressed_var_quantile"]) / 100
    static_limit = np.floor(budget / stressed / 1e6 * 2) / 2 * 1e6        # round down to 0.5M
    var_static = g["var"] / 100 * static_limit
    var_10m = g["var"] / 100 * lc["exposure_usd"]
    # realised check: losses of a position held at the static limit vs the budget
    loss_static = g["loss"] / 100 * static_limit
    return {"model": model, "capital_usd": lc["capital_usd"], "var_budget_usd": budget,
            "static_limit_usd": static_limit,
            "share_days_10M_exceeds_budget": float((var_10m > budget).mean()),
            "share_days_static_limit_exceeds_budget": float((var_static > budget).mean()),
            "days_loss_at_static_limit_above_budget": int((loss_static > budget).sum()),
            "worst_day_loss_at_static_limit_usd": float(loss_static.max()),
            "dynamic_limit_today_usd": float(budget / (g["var"].iloc[-1] / 100)),
            "as_of": str(g.index[-1].date())}


def main() -> dict:
    cfg = load_config()
    banner("Stage B5 - limit proposal")
    v = pd.read_parquet(PROCESSED / "var_es.parquet")
    chosen = (PROCESSED / "chosen_var_model.txt").read_text().strip()
    out = {}
    for model in dict.fromkeys([chosen, "GARCH FHS"]):
        t = limit_table(v, model, cfg)
        s = limit_summary(v, model, cfg)
        tag = "chosen" if model == chosen else "alt_garch_fhs"
        save_table(t, f"b5_limits_{tag}", floatfmt=",.4f")
        pd.Series(s).to_csv(PROCESSED / f"b5_limit_summary_{tag}.csv")
        print(f"\n  {model} ({tag}):")
        print(t.round(4).to_string())
        for k, val in s.items():
            print(f"    {k:<42} {val:,.4f}" if isinstance(val, float) else f"    {k:<42} {val}")
        out[tag] = s
    return out


if __name__ == "__main__":
    main()
