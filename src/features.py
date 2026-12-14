"""Stage A1 - direction features and target.

Every feature on row t uses only information available at the FIX of day t
(returns up to r_t; macro data dated t-1 or earlier, already lagged in
fx.parquet). The target on row t is about day t+1: y_t = 1{r_{t+1} > 0}.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag4", "ret_lag5",
    "cum_ret_5", "cum_ret_20", "cum_ret_60",
    "rv_20",
    "rate_diff", "rate_diff_chg_20",
    "vix", "vix_chg_5",
    "oil_ret_5",
    "dow_tue", "dow_wed", "dow_thu", "dow_fri",
]


def build_features(df: pd.DataFrame, oil_clip: float = 0.5) -> pd.DataFrame:
    r = df["ret"]
    f = pd.DataFrame(index=df.index)
    for k in range(1, 6):                       # lag 1 = r_t, the latest known return
        f[f"ret_lag{k}"] = r.shift(k - 1)
    for w in (5, 20, 60):
        f[f"cum_ret_{w}"] = r.rolling(w).sum()
    f["rv_20"] = r.rolling(20).std() * np.sqrt(252)
    f["rate_diff"] = df["rate_diff_l1"]
    f["rate_diff_chg_20"] = df["rate_diff_l1"].diff(20)
    f["vix"] = df["vix_l1"]
    f["vix_chg_5"] = df["vix_l1"].diff(5)
    # WTI printed a negative price in Apr 2020: use a simple return, clipped; gaps -> 0 (neutral)
    f["oil_ret_5"] = df["oil_l1"].pct_change(5, fill_method=None).clip(-oil_clip, oil_clip).fillna(0.0)
    dow = df.index.day_of_week
    for d, name in zip(range(1, 5), ["tue", "wed", "thu", "fri"]):
        f[f"dow_{name}"] = (dow == d).astype(float)
    return f[FEATURES]


def build_target(df: pd.DataFrame) -> pd.Series:
    """y_t = 1 if r_{t+1} > 0. NaN on the last row (future unknown)."""
    fwd = df["ret"].shift(-1)
    return (fwd > 0).astype(float).where(fwd.notna()).rename("y")


def model_frame(df: pd.DataFrame, oil_clip: float = 0.5) -> pd.DataFrame:
    """Features + target + forward return + carry, rows with complete features."""
    X = build_features(df, oil_clip)
    out = X.join(build_target(df))
    out["fwd_ret"] = df["ret"].shift(-1)
    out["carry"] = df["carry"]
    return out.dropna(subset=FEATURES)


def lookahead_violations(builder, df: pd.DataFrame, cut_points: list[int]) -> list[str]:
    """Truncation test: features computed on data[:cut] must equal the features
    computed on the full sample, for every row <= cut. A feature that peeks at
    the future (e.g. built with shift(-1)) changes when future rows are added."""
    full = builder(df)
    bad: set[str] = set()
    for cut in cut_points:
        part = builder(df.iloc[:cut])
        a, b = part, full.loc[part.index, part.columns]
        diff = ~np.isclose(a.values, b.values, equal_nan=True, rtol=1e-12, atol=1e-14)
        bad.update(part.columns[diff.any(axis=0)])
    return sorted(bad)
