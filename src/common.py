"""Shared helpers: config, paths, seeds, tables, charts, performance stats."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIG = ROOT / "report" / "figures"
TAB = ROOT / "report" / "tables"

for _p in (RAW, PROCESSED, FIG, TAB):
    _p.mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_env() -> None:
    """Read KEY=VALUE pairs from .env into os.environ (no extra dependency)."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def save_table(df: pd.DataFrame, name: str, index: bool = True, floatfmt: str = ".4f") -> None:
    """Save a table as CSV (machine) and Markdown (report)."""
    df.to_csv(TAB / f"{name}.csv", index=index)
    (TAB / f"{name}.md").write_text(df.to_markdown(index=index, floatfmt=floatfmt) + "\n")


def load_fx() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "fx.parquet")


# ---------------------------------------------------------------- performance

def perf_stats(pnl: pd.Series, positions: pd.Series | None = None, fwd_ret: pd.Series | None = None,
               trading_days: int = 252) -> dict:
    """Annualised stats of a daily P&L series (log-return units, additive)."""
    pnl = pnl.dropna()
    mu, sd = pnl.mean(), pnl.std(ddof=1)
    cum = pnl.cumsum()
    out = {
        "ann_return": mu * trading_days,
        "ann_vol": sd * np.sqrt(trading_days),
        "sharpe": mu / sd * np.sqrt(trading_days) if sd > 0 else np.nan,
        "max_drawdown": (cum - cum.cummax()).min(),
    }
    if positions is not None:
        pos = positions.reindex(pnl.index)
        out["turnover_ann"] = pos.diff().abs().fillna(pos.abs()).mean() * trading_days
        if fwd_ret is not None:
            active = pos != 0
            hits = np.sign(pos[active]) == np.sign(fwd_ret.reindex(pnl.index)[active])
            out["hit_rate"] = hits.mean() if active.any() else np.nan
            out["active_share"] = active.mean()
    return out


def sharpe(x: np.ndarray, trading_days: int = 252) -> float:
    sd = np.std(x, ddof=1)
    return np.mean(x) / sd * np.sqrt(trading_days) if sd > 0 else np.nan


def worst_month(pnl: pd.Series) -> float:
    return pnl.groupby(pnl.index.to_period("M")).sum().min()


# ---------------------------------------------------------------- charts

def shade_stress(ax, cfg: dict, label: bool = True) -> None:
    colors = ["#f4a582", "#92c5de", "#c2a5cf"]
    for i, (name, (a, b)) in enumerate(cfg["stress_windows"].items()):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=colors[i % 3], alpha=0.45,
                   label=name if label else None, lw=0)


def style_ax(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)
