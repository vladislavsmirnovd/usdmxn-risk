"""Merge raw series onto the FIX calendar -> data/processed/fx.parquet.

Alignment rules (see NOTES.md):
* calendar = days with a published FIX rate, from config data.start;
* ret_t = ln(S_t / S_{t-1}); positive = peso weakened;
* macro series (VIX, DFF, TIIE, WTI) are put on a business-day grid,
  forward-filled at most `max_ffill_days`, then lagged by one business day,
  so row t only sees values dated t-1 or earlier (FIX is set at midday);
* carry_t = (US rate - MX rate) / 100 / 252 for a long-USD position held t -> t+1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import PROCESSED, RAW, banner, load_config


def carry_per_day(us_rate_pct, mx_rate_pct, trading_days: int = 252):
    """Daily carry of a LONG-USD / short-MXN position, in return units.
    Negative when Mexican rates exceed US rates: holding USD against MXN costs money."""
    return (us_rate_pct - mx_rate_pct) / 100 / trading_days


def _read(name: str) -> pd.Series:
    df = pd.read_csv(RAW / f"{name}.csv", parse_dates=["date"])
    return df.set_index("date")["value"].sort_index()


def build_dataset(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    dc = cfg["data"]
    fix = _read("banxico_fix")
    fix = fix[~fix.index.duplicated()]

    grid = pd.bdate_range(fix.index.min() - pd.Timedelta(days=40), fix.index.max())
    macro = pd.DataFrame({
        "vix": _read("fred_vix"),
        "us_rate": _read("fred_us_rate"),
        "mx_rate": _read("banxico_tiie"),
        "oil": _read("fred_oil"),
    })
    # put every macro series on the business-day grid, limited forward fill, 1-bday lag
    macro = macro.reindex(macro.index.union(grid)).sort_index().ffill(limit=dc["max_ffill_days"])
    macro = macro.reindex(grid).shift(dc["macro_lag_bdays"])
    macro.columns = [f"{c}_l1" for c in macro.columns]

    df = pd.DataFrame({"fix": fix})
    df["ret"] = np.log(df["fix"]).diff()
    df = df.join(macro, how="left")

    yf = pd.read_csv(RAW / "yf_ohlc.csv", parse_dates=["date"]).set_index("date")
    yf = yf[~yf.index.duplicated()].add_prefix("yf_")
    df = df.join(yf, how="left")  # same-day bar: only used as a variance proxy, never as a feature

    df["rate_diff_l1"] = df["us_rate_l1"] - df["mx_rate_l1"]
    df["carry"] = carry_per_day(df["us_rate_l1"], df["mx_rate_l1"], dc["trading_days"])

    df = df[df.index >= dc["start"]]
    n0 = len(df)
    # oil is optional (spec): a gap in WTI never removes a FIX day, the feature is left NaN
    n_oil = df["oil_l1"].isna().sum()
    if n_oil:
        print(f"  WTI still missing after ffill on {n_oil} FIX days (optional series, kept as NaN): "
              f"{list(df.index[df.oil_l1.isna()].date)}")
    need = ["ret", "vix_l1", "us_rate_l1", "mx_rate_l1"]
    missing = df[need].isna().any(axis=1)
    print(f"  dropping {missing.sum()} of {n0} FIX days with required series missing")
    if missing.any():
        print(f"  dropping {missing.sum()} of {n0} FIX days with macro still missing after "
              f"{dc['max_ffill_days']}-day ffill: {list(df.index[missing].date)[:10]}")
    df = df[~missing]
    df.index.name = "date"
    df.to_parquet(PROCESSED / "fx.parquet")
    return df


def summarize(df: pd.DataFrame) -> None:
    r = df["ret"]
    print(f"  rows {len(df)}  {df.index.min().date()} -> {df.index.max().date()}")
    print(f"  FIX {df.fix.iloc[0]:.4f} -> {df.fix.iloc[-1]:.4f}   max {df.fix.max():.4f} on {df.fix.idxmax().date()}")
    print(f"  daily ret: mean {r.mean()*1e4:.2f} bp, sd {r.std()*100:.3f}%, ann vol {r.std()*np.sqrt(252)*100:.1f}%, "
          f"skew {r.skew():.2f}, ex-kurt {r.kurt():.1f}, up-day share {(r > 0).mean():.3f}")
    print(f"  carry (long USD) mean {df.carry.mean()*252*100:.2f}% p.a.; negative on {(df.carry < 0).mean():.1%} of days")
    print(f"  autocorr r(1) {r.autocorr(1):.3f}   autocorr r^2(1) {(r**2).autocorr(1):.3f}   |r|(1) {r.abs().autocorr(1):.3f}")
    yfr = np.log(df.yf_close).diff()
    print(f"  corr(FIX ret, yfinance close ret) {r.corr(yfr):.3f};  yfinance bars missing on {df.yf_close.isna().sum()} FIX days")


def main() -> None:
    banner("Stage 0 - dataset")
    df = build_dataset()
    summarize(df)


if __name__ == "__main__":
    main()
