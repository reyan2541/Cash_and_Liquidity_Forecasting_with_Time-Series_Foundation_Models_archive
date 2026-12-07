"""Forecast accuracy, probabilistic and business (stock-out cost) metrics.

All functions take arrays shaped [n_origins, n_series, H] (point / actuals) or
[n_origins, n_series, H, n_quantiles] (quantiles) and ignore unobserved
(NaN) actuals.
"""
from __future__ import annotations

import numpy as np

from . import config


def mase_scale(y_hist: np.ndarray, season: int = config.SEASON) -> np.ndarray:
    """In-sample MAE of the seasonal-naive forecast, per series (observed pairs only)."""
    d = np.abs(y_hist[:, season:] - y_hist[:, :-season])
    return np.nanmean(d, axis=1)


def scaled_abs_errors(y: np.ndarray, f: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """|y-f| / scale with NaN where y is unobserved. scales: [O, N]."""
    return np.abs(y - f) / scales[..., None]


def smape_terms(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    denom = np.abs(y) + np.abs(f)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 200.0 * np.abs(y - f) / denom


def mase(y, f, scales) -> float:
    """Mean over (origin, series) of the per-window MASE."""
    e = scaled_abs_errors(y, f, scales)
    return float(np.nanmean(np.nanmean(e, axis=2)))


def smape(y, f) -> float:
    s = smape_terms(y, f)
    return float(np.nanmean(np.nanmean(s, axis=2)))


def pinball(y: np.ndarray, q_pred: np.ndarray, q: float) -> np.ndarray:
    diff = y - q_pred
    return np.maximum(q * diff, (q - 1.0) * diff)


def wql(y: np.ndarray, qf: np.ndarray, quantiles=config.QUANTILES) -> float:
    """Weighted (scaled) quantile loss averaged over the quantile grid."""
    obs = ~np.isnan(y)
    denom = np.nansum(np.abs(y))
    tot = 0.0
    for k, q in enumerate(quantiles):
        tot += 2.0 * np.nansum(np.where(obs, pinball(y, qf[..., k], q), np.nan)) / denom
    return float(tot / len(quantiles))


def newsvendor(y: np.ndarray, stock: np.ndarray, cu=config.COST_UNDER, co=config.COST_OVER) -> dict:
    """Cost of loading ``stock`` cash units when demand turns out to be ``y``."""
    obs = ~np.isnan(y)
    short = np.where(obs, np.maximum(y - stock, 0.0), np.nan)
    over = np.where(obs, np.maximum(stock - y, 0.0), np.nan)
    cost = cu * short + co * over
    return {
        "cost_rel": float(np.nansum(cost) / np.nansum(y)),     # cost per unit of demand
        "stockout_rate": float(np.nanmean(np.where(obs, (y > stock).astype(float), np.nan))),
        "unmet_share": float(np.nansum(short) / np.nansum(y)),
        "idle_cash_ratio": float(np.nansum(over) / np.nansum(y)),
    }


def coverage(y, lo, hi) -> float:
    obs = ~np.isnan(y)
    inside = (y >= lo) & (y <= hi)
    return float(np.nanmean(np.where(obs, inside.astype(float), np.nan)))


def per_series_mase(y, f, scales) -> np.ndarray:
    """[N] MASE per series averaged over origins."""
    e = scaled_abs_errors(y, f, scales)
    return np.nanmean(np.nanmean(e, axis=2), axis=0)


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = config.SEED):
    """Paired bootstrap over series of mean(a-b). Returns (mean, lo95, hi95, p(a>=b))."""
    rng = np.random.default_rng(seed)
    d = a - b
    d = d[~np.isnan(d)]
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)), float(
        np.mean(boots >= 0)
    )
