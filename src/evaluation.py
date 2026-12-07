"""Evaluation helpers shared by the evaluation, error-analysis and report scripts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, data, metrics, store

LABELS = {
    "seasonal_naive": "Seasonal naive",
    "ets": "AutoETS",
    "arima": "AutoARIMA",
    "lightgbm": "LightGBM (tuned)",
    "lightgbm_nocal": "LightGBM, no calendar",
    "chronos_bolt_tiny_zs": "Chronos-Bolt-Tiny ZS",
    "chronos_bolt_small_zs": "Chronos-Bolt-Small ZS",
    "chronos_bolt_base_zs": "Chronos-Bolt-Base ZS",
    "chronos2_small_zs": "Chronos-2-Small ZS",
    "chronos2_zs": "Chronos-2 ZS",
    "chronos2_zs_cov": "Chronos-2 ZS + calendar",
    "chronos_bolt_small_ft": "Chronos-Bolt-Small FT",
    "chronos2_ft": "Chronos-2 FT",
    "chronos2_ft_cov": "Chronos-2 FT + calendar",
    "chronos2_ft_s25": "Chronos-2 FT, 25 steps",
    "chronos2_ft_lora": "Chronos-2 FT (LoRA)",
    "chronos2_ft_lora": "Chronos-2 FT (LoRA)",
}
GROUPS = {
    "seasonal_naive": "Baseline", "ets": "Baseline", "arima": "Baseline",
    "lightgbm": "Baseline", "lightgbm_nocal": "Ablation",
}


def label(name: str) -> str:
    if name in LABELS:
        return LABELS[name]
    if name.startswith("chronos2_zs_ctx"):
        return f"Chronos-2 ZS, context {name.replace('chronos2_zs_ctx', '')}d"
    if name.startswith("chronos_bolt_base_zs_ctx"):
        return f"Chronos-Bolt-Base ZS, context {name.replace('chronos_bolt_base_zs_ctx', '')}d"
    return name


def group(name: str) -> str:
    if name in GROUPS:
        return GROUPS[name]
    if name.endswith("_zs") or "_zs_" in name:
        return "Zero-shot TSFM"
    if "_ft" in name:
        return "Fine-tuned TSFM"
    return "Other"


class Evaluator:
    """Holds actuals and MASE scales for a set of origins."""

    def __init__(self, cutoffs=None):
        self.y, self.mask, self.dates, self.ids = data.load()
        self.cal = data.calendar_features(self.dates)
        self.cutoffs = list(cutoffs or config.TEST_CUTOFFS)
        H = config.HORIZON
        self.Y = np.stack([self.y[:, c:c + H] for c in self.cutoffs])                 # [O,N,H]
        self.S = np.stack([metrics.mase_scale(self.y[:, :c]) for c in self.cutoffs])   # [O,N]
        self.target_dates = [self.dates[c:c + H] for c in self.cutoffs]

    def load(self, name):
        f = store.load(name)
        assert f["cutoffs"] == self.cutoffs, (name, f["cutoffs"], self.cutoffs)
        return f

    def summary(self, name) -> dict:
        f = self.load(name)
        q = f["q"]
        med = q[..., config.QUANTILES.index(0.5)]
        k90 = config.QUANTILES.index(config.SERVICE_QUANTILE)
        nv = metrics.newsvendor(self.Y, q[..., k90])
        row = {
            "model": name,
            "label": label(name),
            "group": group(name),
            "MASE": metrics.mase(self.Y, med, self.S),
            "sMAPE": metrics.smape(self.Y, med),
            "wQL": metrics.wql(self.Y, q),
            "cov80": metrics.coverage(self.Y, q[..., 0], q[..., -1]),
            "stockout_cost": nv["cost_rel"],
            "stockout_rate": nv["stockout_rate"],
            "idle_cash": nv["idle_cash_ratio"],
            "seconds": f["seconds"],
        }
        for b, (lo, hi) in config.HORIZON_BUCKETS.items():
            row[f"MASE_h{b}"] = metrics.mase(self.Y[:, :, lo - 1:hi], med[:, :, lo - 1:hi], self.S)
            row[f"sMAPE_h{b}"] = metrics.smape(self.Y[:, :, lo - 1:hi], med[:, :, lo - 1:hi])
        for o in range(len(self.cutoffs)):
            row[f"MASE_o{o + 1}"] = metrics.mase(self.Y[o:o + 1], med[o:o + 1], self.S[o:o + 1])
        return row

    def per_series_mase(self, name) -> np.ndarray:
        med = self.load(name)["q"][..., config.QUANTILES.index(0.5)]
        return metrics.per_series_mase(self.Y, med, self.S)

    def scaled_errors(self, name) -> np.ndarray:
        med = self.load(name)["q"][..., config.QUANTILES.index(0.5)]
        return metrics.scaled_abs_errors(self.Y, med, self.S)   # [O,N,H]

    def cost_curve(self, name, qlevels=(0.5, 0.6, 0.7, 0.8, 0.9)) -> dict:
        q = self.load(name)["q"]
        out = {}
        for ql in qlevels:
            k = config.QUANTILES.index(ql)
            cu, co = ql / (1 - ql), 1.0
            out[ql] = metrics.newsvendor(self.Y, q[..., k], cu=cu, co=co)["cost_rel"]
        return out

    def reliability(self, name) -> list[float]:
        """Empirical P(y <= q_tau) for every quantile level tau."""
        q = self.load(name)["q"]
        obs = ~np.isnan(self.Y)
        return [float(np.nanmean(np.where(obs, (self.Y <= q[..., k]).astype(float), np.nan)))
                for k in range(len(config.QUANTILES))]
