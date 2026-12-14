"""Kupiec / Christoffersen against hand-computed values, and VaR formula checks."""
import numpy as np
import pytest
from scipy import integrate, stats

from src.tests_stats import dm_test
from src.var import std_t_es, std_t_quantile
from src.var_backtest import christoffersen, kupiec_pof


def test_kupiec_matches_hand_computed_example():
    # T = 250 days, x = 5 breaches, p = 1%  ->  pi_hat = 0.02
    # ln L0 = 245 ln(0.99) + 5 ln(0.01) = -2.462333 - 23.025851 = -25.488184
    # ln L1 = 245 ln(0.98) + 5 ln(0.02) = -4.949663 - 19.560115 = -24.509778
    # LR    = -2 (-25.488184) + 2 (-24.509778) = 1.956812  ; p = chi2(1).sf = 0.1618
    b = np.zeros(250, int)
    b[[10, 60, 120, 180, 240]] = 1
    lr, p = kupiec_pof(b, 0.01)
    assert lr == pytest.approx(1.9568, abs=1e-3)
    assert p == pytest.approx(0.1618, abs=1e-3)


def test_kupiec_zero_breaches():
    lr, _ = kupiec_pof(np.zeros(500, int), 0.01)
    assert lr == pytest.approx(-2 * 500 * np.log(0.99))


def test_christoffersen_detects_clustering():
    spread = np.zeros(1000, int)
    spread[::100] = 1                       # 10 isolated breaches
    clustered = np.zeros(1000, int)
    clustered[500:510] = 1                  # 10 breaches in a row
    assert christoffersen(spread, 0.01)["p_ind"] > 0.5
    assert christoffersen(clustered, 0.01)["p_ind"] < 1e-6


def test_standardised_t_quantile_and_es():
    nu = np.array([5.0])
    q = std_t_quantile(0.01, nu)[0]
    # unit variance: P(Z < q) = 1%
    assert stats.t.cdf(q / np.sqrt(3 / 5), 5) == pytest.approx(0.01)
    # ES = -E[Z | Z < q] by numerical integration
    s = np.sqrt(3 / 5)
    num, _ = integrate.quad(lambda z: z * stats.t.pdf(z / s, 5) / s, -np.inf, q)
    assert std_t_es(0.01, nu)[0] == pytest.approx(-num / 0.01, rel=1e-6)
    # large nu -> normal
    assert -std_t_quantile(0.01, np.array([1e6]))[0] == pytest.approx(2.3263, abs=1e-3)


def test_dm_sign_and_power():
    rng = np.random.default_rng(1)
    base = rng.normal(1, 0.5, 2000)
    better = base - 0.1 + rng.normal(0, 0.2, 2000)
    r = dm_test(better, base)
    assert r["dm_stat"] < 0 and r["p_less"] < 1e-6
