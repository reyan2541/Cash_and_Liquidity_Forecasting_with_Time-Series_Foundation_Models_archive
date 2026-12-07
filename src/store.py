"""Save / load quantile forecasts in one common format.

A forecast file results/forecasts/<name>.npz holds
  q        : float32 [n_origins, n_series, H, n_quantiles]
  cutoffs  : int     [n_origins]
  quantiles: float   [n_quantiles]
  seconds  : float   wall-clock seconds spent producing all forecasts
"""
from __future__ import annotations

import json

import numpy as np

from . import config


def save(name: str, q: np.ndarray, cutoffs, seconds: float, meta: dict | None = None) -> None:
    q = np.asarray(q, dtype=np.float32)
    assert q.ndim == 4 and q.shape[-1] == len(config.QUANTILES), q.shape
    # enforce monotone quantiles (non-crossing) for every model
    q = np.sort(q, axis=-1)
    np.savez_compressed(
        config.FORECASTS / f"{name}.npz",
        q=q,
        cutoffs=np.asarray(cutoffs),
        quantiles=np.asarray(config.QUANTILES),
        seconds=np.asarray(seconds),
        meta=np.asarray(json.dumps(meta or {})),
    )


def load(name: str) -> dict:
    z = np.load(config.FORECASTS / f"{name}.npz", allow_pickle=False)
    return {
        "q": z["q"].astype(np.float64),
        "cutoffs": z["cutoffs"].tolist(),
        "seconds": float(z["seconds"]),
        "meta": json.loads(str(z["meta"])),
    }


def exists(name: str) -> bool:
    return (config.FORECASTS / f"{name}.npz").exists()
