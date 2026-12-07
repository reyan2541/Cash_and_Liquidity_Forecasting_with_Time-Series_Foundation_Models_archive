"""Global LightGBM baseline: direct multi-horizon quantile regression.

One model per quantile is trained on all ATMs jointly. Each training row is
(series i, forecast origin t, horizon h) with features computed from the
history y[:, :t] only and target y[t+h-1]; all values are divided by the
series' mean over the last 28 days before the origin, so the model learns
scale-free patterns. Rows whose target is unobserved are dropped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

LAGS = 14
CAL_COLS = ["dow", "dom", "month", "is_holiday", "holiday_dist", "xmas_period", "month_end"]


def _features_for_origin(y_imp, y_obs, cal_arr, t, H, use_calendar=True):
    """Feature matrix for all series at origin t and horizons 1..H -> (X [n*H, F], tau [n*H])."""
    n = y_imp.shape[0]
    hist = y_imp[:, :t]
    s = hist[:, -28:].mean(axis=1)
    s = np.where(s <= 0, 1.0, s)
    hs = np.arange(1, H + 1)
    tau = t + hs - 1                                     # target day index
    feats = {}
    rep = lambda v: np.repeat(v[:, None], H, axis=1)     # noqa: E731
    for k in range(1, LAGS + 1):
        feats[f"lag_{k}"] = rep(hist[:, -k] / s)
    # same weekday as the target, most recent ones before the origin
    wk = np.ceil(hs / 7).astype(int)                     # weeks back needed
    sw = []
    for j in range(4):
        idx = tau - 7 * (wk + j)
        sw.append(hist[:, idx] / s[:, None])
    feats["sw_1"], feats["sw_2"] = sw[0], sw[1]
    feats["sw_mean4"] = np.mean(sw, axis=0)
    feats["roll_mean_7"] = rep(hist[:, -7:].mean(1) / s)
    feats["roll_mean_91"] = rep(hist[:, -91:].mean(1) / s)
    feats["roll_std_28"] = rep(hist[:, -28:].std(1) / s)
    feats["missing_28"] = rep(np.isnan(y_obs[:, t - 28:t]).mean(1))
    feats["log_scale"] = rep(np.log(s))
    # one year back (same weekday, 52 weeks): annual effects such as Christmas
    yidx = tau - 364
    ok = yidx >= 0
    ly = np.full((n, H), np.nan)
    ly[:, ok] = y_imp[:, yidx[ok]] / s[:, None]
    feats["lag_364"] = ly
    feats["h"] = np.tile(hs, (n, 1)).astype(float)
    if use_calendar:
        for j, c in enumerate(CAL_COLS):
            feats[c] = np.tile(cal_arr[tau, j], (n, 1))
    else:
        feats["dow"] = np.tile(cal_arr[tau, 0], (n, 1))   # weekday is always known
    X = np.stack([v.reshape(-1) for v in feats.values()], axis=1).astype(np.float32)
    return X, list(feats.keys()), s, tau


def build_training(y_imp, y_obs, cal: pd.DataFrame, cutoff: int, H: int = config.HORIZON,
                   first_origin: int = 120, step: int = 5, use_calendar=True):
    """Rows for every origin t in [first_origin, cutoff) whose target day < cutoff."""
    cal_arr = cal[CAL_COLS].to_numpy(dtype=np.float64)
    Xs, ys = [], []
    names = None
    for t in range(first_origin, cutoff, step):
        X, names, s, tau = _features_for_origin(y_imp, y_obs, cal_arr, t, H, use_calendar)
        tgt = y_obs[:, np.minimum(tau, y_obs.shape[1] - 1)] / s[:, None]
        valid = (tau < cutoff)[None, :] & ~np.isnan(tgt)
        Xs.append(X[valid.reshape(-1)])
        ys.append(tgt.reshape(-1)[valid.reshape(-1)])
    return np.concatenate(Xs), np.concatenate(ys), names


def build_origin(y_imp, y_obs, cal: pd.DataFrame, t: int, H: int = config.HORIZON, use_calendar=True):
    cal_arr = cal[CAL_COLS].to_numpy(dtype=np.float64)
    X, names, s, tau = _features_for_origin(y_imp, y_obs, cal_arr, t, H, use_calendar)
    return X, s, names


def params(num_leaves=63, min_data_in_leaf=200, learning_rate=0.1, alpha=0.5):
    return {
        "objective": "quantile",
        "alpha": alpha,
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "min_data_in_leaf": min_data_in_leaf,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "verbose": -1,
        "seed": config.SEED,
        "deterministic": True,
        "num_threads": 8,
    }
