"""Classical local baselines via statsforecast: seasonal naive, AutoETS, AutoARIMA.

Each model is re-fitted at every forecast origin on the (causally imputed)
history only, which is the standard rolling-origin protocol for local models.
Prediction intervals at levels 20/40/60/80 % are converted to the common
nine-quantile grid 0.1 ... 0.9.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

LEVELS = [20, 40, 60, 80]


def _to_long(y_hist: np.ndarray, dates: pd.DatetimeIndex) -> pd.DataFrame:
    n, T = y_hist.shape
    return pd.DataFrame(
        {
            "unique_id": np.repeat(np.arange(n), T),
            "ds": np.tile(dates[:T], n),
            "y": y_hist.reshape(-1),
        }
    )


def make_model(name: str):
    from statsforecast.models import AutoARIMA, AutoETS, SeasonalNaive

    if name == "seasonal_naive":
        return SeasonalNaive(season_length=config.SEASON)
    if name == "ets":
        return AutoETS(season_length=config.SEASON)
    if name == "arima":
        return AutoARIMA(season_length=config.SEASON)
    raise ValueError(name)


def forecast(name: str, y_imp: np.ndarray, dates: pd.DatetimeIndex, cutoff: int, h: int = config.HORIZON):
    """Return quantile forecasts [n_series, h, 9] from history y_imp[:, :cutoff]."""
    from statsforecast import StatsForecast

    model = make_model(name)
    sf = StatsForecast(models=[model], freq="D", n_jobs=-1)
    df = _to_long(y_imp[:, :cutoff], dates)
    fc = sf.forecast(df=df, h=h, level=LEVELS).sort_values(["unique_id", "ds"])
    alias = repr(model)
    n = y_imp.shape[0]
    cols = {
        0.1: f"{alias}-lo-80", 0.2: f"{alias}-lo-60", 0.3: f"{alias}-lo-40", 0.4: f"{alias}-lo-20",
        0.5: alias,
        0.6: f"{alias}-hi-20", 0.7: f"{alias}-hi-40", 0.8: f"{alias}-hi-60", 0.9: f"{alias}-hi-80",
    }
    out = np.stack([fc[cols[q]].to_numpy().reshape(n, h) for q in config.QUANTILES], axis=-1)
    return np.maximum(out, 0.0)   # withdrawals are non-negative
