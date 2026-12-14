"""Look-ahead tests: features at t use data up to t only; the target is about t+1."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from src.direction import fit_predict_logit
from src.features import FEATURES, build_features, build_target, lookahead_violations, model_frame
from src.volatility import ewma_variance, har_design, lgbm_vol_features


def test_features_pass_truncation_test(synthetic_fx):
    assert lookahead_violations(build_features, synthetic_fx, [400, 800, 1200]) == []


def test_feature_built_with_shift_minus_one_fails(synthetic_fx):
    def leaky_builder(df):
        f = build_features(df)
        f["leak"] = df["ret"].shift(-1)          # tomorrow's return: must be caught
        return f
    assert lookahead_violations(leaky_builder, synthetic_fx, [400, 800, 1200]) == ["leak"]


def test_target_is_next_day_sign(synthetic_fx):
    y = build_target(synthetic_fx)
    r = synthetic_fx["ret"]
    assert (y.iloc[:-1].values == (r.shift(-1).iloc[:-1] > 0).astype(float).values).all()
    assert np.isnan(y.iloc[-1])


def test_shifting_target_changes_accuracy(synthetic_fx):
    """With the correct target accuracy is ~coin-flip; shifting the target one
    day (so it equals the sign of today's return, a feature) must change it
    dramatically. If the two were close, the target would be misaligned."""
    mf = model_frame(synthetic_fx).dropna(subset=["y"])
    tr, te = mf.iloc[:900], mf.iloc[900:]
    p_ok = fit_predict_logit(tr[FEATURES], tr.y, te[FEATURES], 1.0, 42)
    acc_ok = accuracy_score(te.y, p_ok > 0.5)
    shifted = lambda d: (d.ret_lag1 > 0).astype(float)
    p_sh = fit_predict_logit(tr[FEATURES], shifted(tr), te[FEATURES], 1.0, 42)
    acc_sh = accuracy_score(shifted(te), p_sh > 0.5)
    assert acc_ok < 0.6
    assert acc_sh > 0.95
    assert acc_sh - acc_ok > 0.3


def test_vol_forecast_for_day_j_ignores_x_j(synthetic_fx):
    """Changing x_j must not change any forecast for day j or earlier."""
    x = 100 * synthetic_fx["ret"].values
    j = 1000
    x2 = x.copy()
    x2[j] *= 10
    s1, s2 = ewma_variance(x, 0.94, 100), ewma_variance(x2, 0.94, 100)
    assert np.allclose(s1[: j + 1], s2[: j + 1], equal_nan=True) and not np.isclose(s1[j + 1], s2[j + 1])
    # HAR / LightGBM rows are origins: row j-1 is used for the forecast of day j
    assert np.allclose(har_design(x)[: j], har_design(x2)[: j], equal_nan=True)
    f1 = lgbm_vol_features(x, s1, synthetic_fx.vix_l1.values, 1e-3)
    f2 = lgbm_vol_features(x2, s2, synthetic_fx.vix_l1.values, 1e-3)
    pd.testing.assert_frame_equal(f1.iloc[:j], f2.iloc[:j])
