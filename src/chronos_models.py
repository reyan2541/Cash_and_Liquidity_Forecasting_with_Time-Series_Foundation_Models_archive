"""Chronos-Bolt and Chronos-2 wrappers: zero-shot forecasting and fine-tuning.

Chronos models receive the raw history with NaN at unobserved days (they mask
missing values natively) instead of an imputed series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from . import config, data

MODEL_IDS = {
    "chronos_bolt_tiny": "amazon/chronos-bolt-tiny",
    "chronos_bolt_small": "amazon/chronos-bolt-small",
    "chronos_bolt_base": "amazon/chronos-bolt-base",
    "chronos2_small": "autogluon/chronos-2-small",
    "chronos2": "amazon/chronos-2",
}

COVARIATES = ["is_holiday", "holiday_dist", "xmas_period", "month_end"]


def load_pipeline(key_or_path: str):
    from chronos import BaseChronosPipeline

    path = MODEL_IDS.get(key_or_path, key_or_path)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    return BaseChronosPipeline.from_pretrained(path, device_map="cpu", torch_dtype=torch.float32)


def build_inputs(y: np.ndarray, cutoff: int, context: int | None = None,
                 cal: pd.DataFrame | None = None, h: int = config.HORIZON):
    """Histories y[:, start:cutoff] (NaN kept). If ``cal`` is given, returns
    Chronos-2 dict inputs with known-future calendar covariates."""
    start = 0 if context is None else max(0, cutoff - context)
    out = []
    for i in range(y.shape[0]):
        target = y[i, start:cutoff].astype(np.float32)
        if cal is None:
            out.append(torch.tensor(target))
        else:
            past = {c: cal[c].to_numpy()[start:cutoff].astype(np.float32) for c in COVARIATES}
            fut = {c: cal[c].to_numpy()[cutoff:cutoff + h].astype(np.float32) for c in COVARIATES}
            out.append({"target": target, "past_covariates": past, "future_covariates": fut})
    return out


@torch.no_grad()
def predict(pipe, inputs, h: int = config.HORIZON, batch_size: int = 64) -> np.ndarray:
    """Quantile forecasts [n_series, h, 9] on the common grid."""
    from chronos import Chronos2Pipeline

    kw = {"batch_size": batch_size} if isinstance(pipe, Chronos2Pipeline) else {}
    q, _ = pipe.predict_quantiles(inputs, prediction_length=h, quantile_levels=config.QUANTILES, **kw)
    if isinstance(q, list):
        q = torch.stack([t.squeeze(0) if t.ndim == 3 else t for t in q])
    q = q.detach().cpu().numpy().astype(np.float64)
    return np.maximum(q, 0.0)


def finetune_inputs(y: np.ndarray, cutoff: int, cal: pd.DataFrame | None = None):
    """Training series for fine-tuning: full history up to ``cutoff`` (NaN kept)."""
    out = []
    for i in range(y.shape[0]):
        target = y[i, :cutoff].astype(np.float32)
        if cal is None:
            out.append({"target": target})
        else:
            past = {c: cal[c].to_numpy()[:cutoff].astype(np.float32) for c in COVARIATES}
            out.append({"target": target, "past_covariates": past,
                        "future_covariates": {c: None for c in COVARIATES}})
    return out
