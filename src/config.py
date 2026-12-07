"""Central configuration: paths, evaluation protocol, cost model and seeds.

Every script imports from here so that the evaluation protocol is defined in
exactly one place.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FORECASTS = RESULTS / "forecasts"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
MODELS = ROOT / "models"
REPORT_FIGURES = ROOT / "report" / "figures"

for _p in (DATA_RAW, DATA_PROCESSED, FORECASTS, TABLES, FIGURES, MODELS, REPORT_FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Data source (Hugging Face mirror of the original NN5 competition data,
# 111 series x 791 days including the 56-day competition test period).
# ---------------------------------------------------------------------------
HF_REPO = "autogluon/chronos_datasets"
HF_FILE = "nn5/train-00000-of-00001.parquet"
RAW_FILE = DATA_RAW / "nn5_daily.parquet"

# ---------------------------------------------------------------------------
# Evaluation protocol (rolling origin, forward in time; no random splits)
#   day index is 0-based; a "cutoff" c means history = y[:c], forecast y[c:c+H]
# ---------------------------------------------------------------------------
SEASON = 7                 # weekly seasonality, used by MASE and baselines
HORIZON = 56               # NN5 competition horizon (8 weeks)
VAL_CUTOFF = 567           # validation window 1997-10-06 .. 1997-11-30
TEST_CUTOFFS = [623, 679, 735]   # three non-overlapping 56-day test windows
TRAIN_CUTOFF = TEST_CUTOFFS[0]   # learned models are frozen at this date
HORIZON_BUCKETS = {"1-7": (1, 7), "8-14": (8, 14), "15-28": (15, 28), "29-56": (29, 56)}

# Quantile levels produced by every model (Chronos-Bolt's native grid)
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# ---------------------------------------------------------------------------
# Newsvendor cost model for ATM loading.
#   c_u: cost per unit of unmet demand (stock-out: lost fee income, customer
#        churn, emergency replenishment);  c_o: cost per unit of idle cash
#        per day (opportunity cost, insurance, cash-in-transit).
#   The cost-minimising load is the c_u/(c_u+c_o) quantile of demand.
# ---------------------------------------------------------------------------
COST_UNDER = 9.0
COST_OVER = 1.0
SERVICE_QUANTILE = COST_UNDER / (COST_UNDER + COST_OVER)   # = 0.9

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Fix all random seeds used in the project."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:  # pragma: no cover
        pass
