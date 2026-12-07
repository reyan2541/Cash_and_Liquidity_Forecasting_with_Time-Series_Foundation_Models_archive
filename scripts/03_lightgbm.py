"""Stage 3: tuned global LightGBM quantile baseline.

Protocol (leakage-free):
  1. Hyper-parameter search: train on targets < VAL_CUTOFF, early-stop and
     select on the validation window (VAL_CUTOFF .. +56) by validation MASE.
  2. Re-train the selected configuration on all targets < TRAIN_CUTOFF (the
     first test origin) for every quantile, then freeze the model and forecast
     all three test origins.
Also runs the ablation without calendar / holiday covariates.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import itertools
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config, data, gbm, metrics, store

config.set_seed()
y, mask, dates, ids = data.load()
y_imp = data.impute_causal(y)
cal = data.calendar_features(dates)
H = config.HORIZON
med = config.QUANTILES.index(0.5)


def val_mase(booster, use_calendar):
    X, s, _ = gbm.build_origin(y_imp, y, cal, config.VAL_CUTOFF, H, use_calendar)
    f = booster.predict(X).reshape(-1, H) * s[:, None]
    yt = y[:, config.VAL_CUTOFF:config.VAL_CUTOFF + H][None]
    sc = metrics.mase_scale(y[:, :config.VAL_CUTOFF])[None]
    return metrics.mase(yt, f[None], sc)


def run(use_calendar: bool, name: str):
    t0 = time.time()
    # ---------- 1. tuning on the validation window -------------------------
    Xtr, ytr, names = gbm.build_training(y_imp, y, cal, config.VAL_CUTOFF, H, use_calendar=use_calendar)
    Xva, sva, _ = gbm.build_origin(y_imp, y, cal, config.VAL_CUTOFF, H, use_calendar)
    yva = (y[:, config.VAL_CUTOFF:config.VAL_CUTOFF + H] / sva[:, None]).reshape(-1)
    ok = ~np.isnan(yva)
    print(f"[{name}] training rows (tuning): {len(ytr):,}  features: {len(names)}", flush=True)
    grid = list(itertools.product([31, 127], [100, 500]))
    log = []
    best = None
    for nl, mdl in grid:
        p = gbm.params(num_leaves=nl, min_data_in_leaf=mdl, alpha=0.5)
        dtr = lgb.Dataset(Xtr, ytr, feature_name=names, free_raw_data=False)
        dva = lgb.Dataset(Xva[ok], yva[ok], reference=dtr)
        b = lgb.train(p, dtr, num_boost_round=1000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        m = val_mase(b, use_calendar)
        log.append({"num_leaves": nl, "min_data_in_leaf": mdl, "best_iter": b.best_iteration, "val_mase": m})
        print(f"  leaves={nl} min_leaf={mdl} iters={b.best_iteration} val MASE={m:.4f}", flush=True)
        if best is None or m < best["val_mase"]:
            best = log[-1]
    pd.DataFrame(log).to_csv(config.TABLES / f"tuning_{name}.csv", index=False)
    print(f"  selected: {best}", flush=True)

    # validation forecasts with the selected config (all quantiles) -> stored for reference
    def fit_all(Xt, yt, n_iter):
        boosters = []
        for q in config.QUANTILES:
            p = gbm.params(num_leaves=best["num_leaves"], min_data_in_leaf=best["min_data_in_leaf"], alpha=q)
            boosters.append(lgb.train(p, lgb.Dataset(Xt, yt, feature_name=names), num_boost_round=n_iter))
        return boosters

    def forecast(boosters, t):
        X, s, _ = gbm.build_origin(y_imp, y, cal, t, H, use_calendar)
        return np.stack([b.predict(X).reshape(-1, H) * s[:, None] for b in boosters], axis=-1)

    n_iter = max(50, int(best["best_iter"]))
    bv = fit_all(Xtr, ytr, n_iter)
    store.save(name + "_val", np.maximum(forecast(bv, config.VAL_CUTOFF), 0)[None], [config.VAL_CUTOFF],
               time.time() - t0, {"family": "gbm"})

    # ---------- 2. re-train at the first test origin, freeze, forecast -----
    t1 = time.time()
    Xtr2, ytr2, _ = gbm.build_training(y_imp, y, cal, config.TRAIN_CUTOFF, H, use_calendar=use_calendar)
    bt = fit_all(Xtr2, ytr2, n_iter)
    train_secs = time.time() - t1
    t2 = time.time()
    qs = np.stack([np.maximum(forecast(bt, c), 0) for c in config.TEST_CUTOFFS])
    infer_secs = time.time() - t2
    store.save(name, qs, config.TEST_CUTOFFS, train_secs + infer_secs,
               {"family": "gbm", "train_seconds": train_secs, "infer_seconds": infer_secs,
                "selected": best, "n_iter": n_iter, "train_rows": int(len(ytr2))})
    for q, b in zip(config.QUANTILES, bt):
        b.save_model(str(config.MODELS / f"{name}_q{int(q * 100):02d}.txt"))
    # gain importance + SHAP values (TreeSHAP, built into LightGBM) of the median model
    imp = pd.DataFrame({"feature": names, "gain": bt[med].feature_importance("gain")})
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    imp.sort_values("gain", ascending=False).to_csv(config.TABLES / f"importance_{name}.csv", index=False)
    Xt, _, _ = gbm.build_origin(y_imp, y, cal, config.TEST_CUTOFFS[0], H, use_calendar)
    contrib = bt[med].predict(Xt, pred_contrib=True)[:, :-1]
    shap_df = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(contrib).mean(0)})
    shap_df.sort_values("mean_abs_shap", ascending=False).to_csv(config.TABLES / f"shap_{name}.csv", index=False)
    np.save(config.RESULTS / f"shap_values_{name}.npy", contrib.astype(np.float32))
    print(f"[{name}] train {train_secs:.1f}s infer {infer_secs:.2f}s rows {len(ytr2):,}", flush=True)
    return best


res = {"lightgbm": run(True, "lightgbm"), "lightgbm_nocal": run(False, "lightgbm_nocal")}
(config.TABLES / "lightgbm_selected.json").write_text(json.dumps(res, indent=2))
