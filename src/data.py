"""Loading, missing-value handling and calendar features for NN5.

Missing-data policy (documented in the report, challenge C3):
  * NaN entries are unobserved days.
  * Zero withdrawals at a busy UK ATM almost always mean the machine was out of
    service or empty (demand was *censored*), so zeros are also treated as
    unobserved.
  * Unobserved target days are EXCLUDED from every metric.
  * Models that cannot accept NaN inputs (ETS, ARIMA, LightGBM) receive a
    causally imputed history: the median of the previous four same-weekday
    values. Chronos models receive NaN directly (they mask it natively).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

# England & Wales bank holidays covering the NN5 period (gov.uk historic list).
UK_BANK_HOLIDAYS = pd.to_datetime([
    "1996-01-01", "1996-04-05", "1996-04-08", "1996-05-06", "1996-05-27",
    "1996-08-26", "1996-12-25", "1996-12-26",
    "1997-01-01", "1997-03-28", "1997-03-31", "1997-05-05", "1997-05-26",
    "1997-08-25", "1997-12-25", "1997-12-26",
    "1998-01-01", "1998-04-10", "1998-04-13", "1998-05-04", "1998-05-25",
    "1998-08-31", "1998-12-25", "1998-12-28",
])


def download(force: bool = False) -> None:
    """Download NN5 from the Hugging Face mirror into data/raw/."""
    if config.RAW_FILE.exists() and not force:
        return
    import shutil

    from huggingface_hub import hf_hub_download

    path = hf_hub_download(config.HF_REPO, config.HF_FILE, repo_type="dataset")
    shutil.copy(path, config.RAW_FILE)


def load_raw() -> tuple[np.ndarray, pd.DatetimeIndex, list[str]]:
    """Return (Y [n_series, T] with NaN for missing, dates, series ids)."""
    download()
    df = pd.read_parquet(config.RAW_FILE)
    y = np.stack(df["target"].to_numpy()).astype(np.float64)
    dates = pd.DatetimeIndex(pd.to_datetime(df.iloc[0]["timestamp"]))
    ids = df["id"].tolist()
    return y, dates, ids


def load() -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, list[str]]:
    """Return (Y_obs, observed_mask, dates, ids). Zeros are set to NaN."""
    y, dates, ids = load_raw()
    y = y.copy()
    y[y == 0] = np.nan
    mask = ~np.isnan(y)
    return y, mask, dates, ids


def impute_causal(y: np.ndarray, season: int = config.SEASON, k: int = 4) -> np.ndarray:
    """Fill NaN with the median of the previous ``k`` same-weekday values.

    Only past values are used, so imputing a history never leaks the future.
    For the first ``k`` weeks the weekday median of the first eight weeks is
    used as a start-up value (this only touches 1996 data, far from any test
    window).
    """
    y = np.array(y, dtype=np.float64, copy=True)
    single = y.ndim == 1
    if single:
        y = y[None, :]
    n, T = y.shape
    for i in range(n):
        row = y[i]
        start = row[: 8 * season]
        for t in range(T):
            if np.isnan(row[t]):
                past = [row[t - j * season] for j in range(1, k + 1) if t - j * season >= 0]
                past = [p for p in past if not np.isnan(p)]
                if past:
                    row[t] = float(np.median(past))
                else:
                    same = start[t % season:: season]
                    same = same[~np.isnan(same)]
                    row[t] = float(np.median(same)) if same.size else float(np.nanmedian(start))
    return y[0] if single else y


def calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Known-in-advance calendar covariates for every day."""
    hol = dates.isin(UK_BANK_HOLIDAYS)
    hol_idx = np.where(hol)[0]
    # signed distance (days) to the nearest bank holiday, clipped to +-7
    dist = np.full(len(dates), 7.0)
    for t in range(len(dates)):
        if hol_idx.size:
            d = hol_idx - t
            j = np.argmin(np.abs(d))
            dist[t] = float(np.clip(d[j], -7, 7))
    xmas = ((dates.month == 12) & (dates.day >= 18)) | ((dates.month == 1) & (dates.day <= 3))
    return pd.DataFrame(
        {
            "dow": dates.dayofweek,
            "dom": dates.day,
            "month": dates.month,
            "is_holiday": hol.astype(float),
            "holiday_dist": dist,
            "xmas_period": xmas.astype(float),
            "month_end": (dates.is_month_end | (dates.day >= 28)).astype(float),
        },
        index=dates,
    )
