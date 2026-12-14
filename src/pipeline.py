"""Run the project stage by stage:  python -m src.pipeline <stage> [<stage> ...]

Stages: dataset, direction (A1-A4), vol (B1), var (B2-B5), report, all.
Raw downloads are a separate step (python data/download.py) so that the
pipeline can be re-run offline from cached raw files.
"""
from __future__ import annotations

import sys
import time

from src import backtest, dataset, direction, limits, report, tests_stats, var, var_backtest, vol_target, volatility

STAGES = {
    "dataset": [dataset.main],
    "direction": [direction.main, backtest.main, tests_stats.main],
    "vol": [volatility.main],
    "var": [var.main, var_backtest.main, vol_target.main, limits.main],
    "report": [report.main],
}
STAGES["all"] = [f for k in ["dataset", "direction", "vol", "var", "report"] for f in STAGES[k]]


def main(argv: list[str]) -> None:
    names = argv or ["all"]
    for name in names:
        if name not in STAGES:
            sys.exit(f"unknown stage '{name}'; choose from {list(STAGES)}")
        for fn in STAGES[name]:
            t0 = time.time()
            fn()
            print(f"  [{fn.__module__} done in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main(sys.argv[1:])
