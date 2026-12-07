"""Stage 2: classical baselines (seasonal naive, AutoETS, AutoARIMA).

Re-fitted at every origin on the causally imputed history. Forecasts for the
validation origin are stored with suffix ``_val`` and for the three test
origins without suffix.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import numpy as np

from src import baselines, config, data, store


def main():
    config.set_seed()
    y, mask, dates, ids = data.load()
    y_imp = data.impute_causal(y)

    for name in ["seasonal_naive", "ets", "arima"]:
        for tag, cutoffs in [("_val", [config.VAL_CUTOFF]), ("", config.TEST_CUTOFFS)]:
            t0 = time.time()
            qs = np.stack([baselines.forecast(name, y_imp, dates, c) for c in cutoffs])
            secs = time.time() - t0
            store.save(name + tag, qs, cutoffs, secs, {"family": "statistical", "refit": "every origin"})
            print(f"{name}{tag}: {qs.shape} in {secs:.1f}s", flush=True)


if __name__ == "__main__":  # required: statsforecast uses multiprocessing (spawn on Windows)
    main()
