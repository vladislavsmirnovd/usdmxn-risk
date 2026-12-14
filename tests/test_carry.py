"""Carry sign: long USD against MXN pays carry when Mexican rates are higher."""
import numpy as np
import pandas as pd
import pytest

from src.backtest import strategy_pnl
from src.common import PROCESSED
from src.dataset import carry_per_day


def test_carry_sign_long_usd_negative_when_mx_rates_higher():
    c = carry_per_day(us_rate_pct=5.25, mx_rate_pct=11.0, trading_days=252)
    assert c < 0
    assert c == pytest.approx(-5.75 / 100 / 252)


def test_backtest_books_carry_with_position_sign():
    idx = pd.bdate_range("2020-01-01", periods=5)
    zero_ret = pd.Series(0.0, index=idx)
    carry = pd.Series(carry_per_day(2.0, 7.0), index=idx)
    long_usd = strategy_pnl(pd.Series(1.0, index=idx), zero_ret, carry, cost_bps=0)
    long_mxn = strategy_pnl(pd.Series(-1.0, index=idx), zero_ret, carry, cost_bps=0)
    assert (long_usd < 0).all() and (long_mxn > 0).all()
    assert long_mxn.sum() == pytest.approx(5 * 5 / 100 / 252)


def test_costs_charged_on_position_changes():
    idx = pd.bdate_range("2020-01-01", periods=4)
    pos = pd.Series([1.0, 1.0, -1.0, 0.0], index=idx)
    pnl = strategy_pnl(pos, pd.Series(0.0, index=idx), pd.Series(0.0, index=idx), cost_bps=3)
    # entry 1 unit, hold, flip 2 units, exit 1 unit
    assert np.allclose(pnl.values, [-3e-4, 0, -6e-4, -3e-4])


@pytest.mark.skipif(not (PROCESSED / "fx.parquet").exists(), reason="run make data first")
def test_real_data_carry_is_mostly_negative_for_long_usd():
    df = pd.read_parquet(PROCESSED / "fx.parquet")
    assert (df["carry"] < 0).mean() > 0.9
