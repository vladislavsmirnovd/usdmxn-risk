"""Stage A2 - direction models with annual walk-forward refits.

On 1 January of each year Y in 2015..last, every model is refit on all rows
up to 31 December Y-1 and predicts every day of year Y. Nothing is tuned:
hyper-parameters come from config.yaml (spec values) and are fixed upfront.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import PROCESSED, banner, load_config, load_fx, save_table, set_seed
from src.features import FEATURES, lookahead_violations, build_features, model_frame

MODELS = ["naive", "logit", "lgbm"]
P_CLIP = 1e-6


def fit_predict_naive(y_tr: pd.Series, n: int) -> np.ndarray:
    # majority class of the training window; probability = training up-day frequency
    return np.full(n, y_tr.mean())


def fit_predict_logit(X_tr, y_tr, X_te, C: float, seed: int) -> np.ndarray:
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=seed))
    m.fit(X_tr, y_tr)
    return m.predict_proba(X_te)[:, 1]


def fit_predict_lgbm(X_tr, y_tr, X_te, p: dict, seed: int) -> tuple[np.ndarray, int]:
    """Early stopping on the last 20% of the window (by time), then refit on the
    whole window with the selected number of rounds."""
    base = dict(objective="binary", num_leaves=p["num_leaves"], learning_rate=p["learning_rate"],
                min_child_samples=p["min_child_samples"], subsample=p["subsample"],
                subsample_freq=p["subsample_freq"], colsample_bytree=p["colsample_bytree"],
                random_state=seed, deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1)
    cut = int(len(X_tr) * (1 - p["early_stopping_frac"]))
    m = lgb.LGBMClassifier(n_estimators=p["n_estimators"], **base)
    m.fit(X_tr.iloc[:cut], y_tr.iloc[:cut], eval_X=X_tr.iloc[cut:], eval_y=y_tr.iloc[cut:],
          eval_metric="binary_logloss",
          callbacks=[lgb.early_stopping(p["early_stopping_rounds"], verbose=False)])
    n_best = max(int(m.best_iteration_ or p["n_estimators"]), 10)
    m2 = lgb.LGBMClassifier(n_estimators=n_best, **base)
    m2.fit(X_tr, y_tr)
    return m2.predict_proba(X_te)[:, 1], n_best


def walk_forward(mf: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    seed = cfg["random_seed"]
    dcfg = cfg["direction"]
    mf = mf.dropna(subset=["y"])
    years = range(pd.Timestamp(cfg["periods"]["eval_start"]).year, mf.index.max().year + 1)
    preds, fits = [], []
    for Y in years:
        tr = mf[mf.index < f"{Y}-01-01"]
        te = mf[(mf.index >= f"{Y}-01-01") & (mf.index <= f"{Y}-12-31")]
        if te.empty:
            continue
        Xtr, ytr, Xte = tr[FEATURES], tr["y"], te[FEATURES]
        out = pd.DataFrame(index=te.index)
        out["y"], out["fwd_ret"], out["carry"] = te["y"], te["fwd_ret"], te["carry"]
        out["p_naive"] = fit_predict_naive(ytr, len(te))
        out["p_logit"] = fit_predict_logit(Xtr, ytr, Xte, dcfg["logit_C"], seed)
        out["p_lgbm"], n_best = fit_predict_lgbm(Xtr, ytr, Xte, dcfg["lgbm"], seed)
        preds.append(out)
        fits.append({"year": Y, "train_rows": len(tr), "train_end": tr.index.max().date(),
                     "test_rows": len(te), "train_up_share": ytr.mean(), "lgbm_rounds": n_best})
    return pd.concat(preds), pd.DataFrame(fits).set_index("year")


def class_metrics(y: pd.Series, p: pd.Series) -> dict:
    p = p.clip(P_CLIP, 1 - P_CLIP)
    auc = roc_auc_score(y, p) if p.nunique() > 1 else 0.5
    return {"accuracy": accuracy_score(y, p > 0.5), "auc": auc,
            "log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p)}


def metrics_tables(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for m in MODELS:
        for Y, g in pred.groupby(pred.index.year):
            rows.append({"model": m, "year": Y, "n": len(g), "up_share": g.y.mean(), **class_metrics(g.y, g[f"p_{m}"])})
    by_year = pd.DataFrame(rows).set_index(["model", "year"])
    overall = pd.DataFrame({m: {"n": len(pred), "up_share": pred.y.mean(), **class_metrics(pred.y, pred[f"p_{m}"])}
                            for m in MODELS}).T
    overall.index.name = "model"
    return by_year, overall


def target_shift_check(mf: pd.DataFrame, cfg: dict) -> dict:
    """Sanity check of the alignment: train the logit on the correct target
    (sign of r_{t+1}) and on a target shifted one day back (sign of r_t, which
    is already a feature). The shifted target must give near-perfect accuracy;
    the correct one must not."""
    seed, C = cfg["random_seed"], cfg["direction"]["logit_C"]
    m = mf.dropna(subset=["y"])
    tr, te = m[m.index < cfg["periods"]["eval_start"]], m[m.index >= cfg["periods"]["eval_start"]]
    acc = {}
    for name, ytr, yte in [("correct target y_t=1{r_t+1>0}", tr.y, te.y),
                           ("shifted target 1{r_t>0} (leak)", (tr.ret_lag1 > 0).astype(float), (te.ret_lag1 > 0).astype(float))]:
        p = fit_predict_logit(tr[FEATURES], ytr, te[FEATURES], C, seed)
        acc[name] = accuracy_score(yte, p > 0.5)
    return acc


def main() -> dict:
    cfg = load_config()
    set_seed(cfg["random_seed"])
    warnings.filterwarnings("ignore", category=UserWarning)
    df = load_fx()

    banner("Stage A1 - features and target")
    mf = model_frame(df, cfg["direction"]["oil_ret_clip"])
    print(f"  model rows {len(mf)} ({mf.index.min().date()} -> {mf.index.max().date()}), {len(FEATURES)} features")
    leaks = lookahead_violations(lambda d: build_features(d), df, [1500, 2500, 3500])
    print(f"  look-ahead truncation test: {'PASS (no feature changes when future rows are added)' if not leaks else 'FAIL ' + str(leaks)}")
    acc = target_shift_check(mf, cfg)
    for k, v in acc.items():
        print(f"  target alignment check, logit accuracy 2015+ with {k}: {v:.3f}")

    banner("Stage A2 - walk-forward direction models")
    pred, fits = walk_forward(mf, cfg)
    pred.to_parquet(PROCESSED / "direction_preds.parquet")
    by_year, overall = metrics_tables(pred)
    save_table(fits, "a2_walkforward_fits")
    save_table(by_year, "a2_direction_metrics_by_year")
    save_table(overall, "a2_direction_metrics_overall")
    print(fits.to_string())
    print("\n  overall out-of-sample classification metrics (2015+):")
    print(overall.round(4).to_string())
    return {"overall": overall, "target_check": acc}


if __name__ == "__main__":
    main()
