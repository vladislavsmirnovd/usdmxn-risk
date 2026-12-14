import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def synthetic_fx() -> pd.DataFrame:
    """A fake fx.parquet: random-walk FIX with GARCH-like vol, plus macro columns."""
    rng = np.random.default_rng(0)
    n = 1500
    idx = pd.bdate_range("2012-01-02", periods=n)
    sig = np.empty(n)
    r = np.empty(n)
    sig[0] = 0.006
    r[0] = 0.0
    for t in range(1, n):
        sig[t] = np.sqrt(2e-7 + 0.08 * r[t - 1] ** 2 + 0.9 * sig[t - 1] ** 2)
        r[t] = sig[t] * rng.standard_t(6) / np.sqrt(1.5)
    df = pd.DataFrame(index=idx)
    df["ret"] = r
    df["fix"] = 13 * np.exp(np.cumsum(r))
    df["vix_l1"] = 15 + rng.normal(0, 1, n).cumsum() * 0.1
    df["us_rate_l1"] = 1.0
    df["mx_rate_l1"] = 6.0
    df["oil_l1"] = 60 + rng.normal(0, 1, n).cumsum()
    df["rate_diff_l1"] = df.us_rate_l1 - df.mx_rate_l1
    df["carry"] = df.rate_diff_l1 / 100 / 252
    return df
