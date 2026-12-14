"""Stage B2 - 99% VaR and Expected Shortfall for two exposures.

Units: percent of notional, one day. Losses are positive numbers.
* long USD  (P&L =  x_j): loses when the peso strengthens (x < 0)
* long MXN  (P&L = -x_j): loses when the peso weakens   (x > 0) - the fat tail
Methods per volatility model:
* "t"   parametric: VaR = -(mu + sigma * q), q from the fitted unit-variance t;
        ES from the closed-form Student-t expression;
* "FHS" filtered historical simulation: sigma * empirical quantile / tail mean
        of the model's standardised residuals in the estimation window;
plus plain historical simulation over the last 250 days ("HS-250").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.common import PROCESSED, banner, load_config, load_fx

EXPOSURES = ["long USD", "long MXN"]


def std_t_quantile(p: float, nu: np.ndarray) -> np.ndarray:
    """Lower-tail p-quantile of a unit-variance Student-t (negative)."""
    return stats.t.ppf(p, nu) * np.sqrt((nu - 2) / nu)


def std_t_es(p: float, nu: np.ndarray) -> np.ndarray:
    """Expected shortfall (positive magnitude) of a unit-variance Student-t at tail prob p:
    ES = f_nu(t_p) / p * (nu + t_p^2) / (nu - 1) * sqrt((nu - 2) / nu)."""
    tp = stats.t.ppf(p, nu)
    return stats.t.pdf(tp, nu) / p * (nu + tp ** 2) / (nu - 1) * np.sqrt((nu - 2) / nu)


def var_es_from_forecast(f: pd.DataFrame, p: float) -> dict[tuple[str, str], pd.DataFrame]:
    mu, sig, nu = f["mu"], np.sqrt(f["sigma2"]), f["nu"]
    q, es = -std_t_quantile(p, nu.values), std_t_es(p, nu.values)  # both positive
    return {
        ("t", "long USD"): pd.DataFrame({"var": -mu + sig * q, "es": -mu + sig * es}),
        ("t", "long MXN"): pd.DataFrame({"var": mu + sig * q, "es": mu + sig * es}),
        ("FHS", "long USD"): pd.DataFrame({"var": -(mu + sig * f["zq_lo"]), "es": -(mu + sig * f["zes_lo"])}),
        ("FHS", "long MXN"): pd.DataFrame({"var": mu + sig * f["zq_hi"], "es": mu + sig * f["zes_hi"]}),
    }


def historical_var(x: pd.Series, p: float, window: int) -> dict[str, pd.DataFrame]:
    """VaR for day j from x_{j-window} .. x_{j-1}."""
    roll = x.shift(1).rolling(window)
    q_lo, q_hi = roll.quantile(p), roll.quantile(1 - p)
    xs = x.shift(1)
    es_lo = xs.rolling(window).apply(lambda a: a[a <= np.quantile(a, p)].mean(), raw=True)
    es_hi = xs.rolling(window).apply(lambda a: a[a >= np.quantile(a, 1 - p)].mean(), raw=True)
    return {"long USD": pd.DataFrame({"var": -q_lo, "es": -es_lo}),
            "long MXN": pd.DataFrame({"var": q_hi, "es": es_hi})}


def build_var_table(cfg: dict) -> pd.DataFrame:
    p = 1 - cfg["var"]["var_level"]
    df = load_fx()
    x = 100 * df["ret"]
    fc = pd.read_parquet(PROCESSED / "vol_forecasts.parquet")
    frames = []
    for model in fc.index.get_level_values("model").unique():
        f = fc.xs(model, level="model")
        for (meth, expo), d in var_es_from_forecast(f, p).items():
            d = d.copy()
            d["model"], d["exposure"] = f"{model} {meth}", expo
            frames.append(d)
    eval_idx = fc.xs("GARCH", level="model").index
    for expo, d in historical_var(x, p, cfg["var"]["hs_window"]).items():
        d = d.loc[eval_idx].copy()
        d["model"], d["exposure"] = "HS-250", expo
        frames.append(d)
    out = pd.concat(frames)
    out.index.name = "date"
    out = out.reset_index()
    xr = x.reindex(out["date"]).values
    out["loss"] = np.where(out["exposure"] == "long USD", -xr, xr)
    out["breach"] = (out["loss"] > out["var"]).astype(int)
    return out


def main() -> pd.DataFrame:
    cfg = load_config()
    banner("Stage B2 - VaR and Expected Shortfall (99%, 1 day, % of notional)")
    out = build_var_table(cfg)
    out.to_parquet(PROCESSED / "var_es.parquet")
    s = out.groupby(["model", "exposure"])[["var", "es"]].mean().unstack("exposure")
    print(f"  {out.model.nunique()} VaR models x 2 exposures, {out.date.nunique()} days")
    print("  average VaR / ES (% of notional):")
    print(s.round(3).to_string())
    return out


if __name__ == "__main__":
    main()
