"""Leakage and correctness tests (run: python -m pytest tests -q, or python tests/test_leakage.py).

A forecaster is leakage-free if nothing it receives at origin t changes when
values at or after t are altered. We check this for the causal imputation, the
LightGBM feature builder, the LightGBM training set and the Chronos inputs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src import chronos_models as cm
from src import config, data, gbm, metrics

Y, MASK, DATES, IDS = data.load()
CAL = data.calendar_features(DATES)


def _future_corrupted(y, t, seed=0):
    rng = np.random.default_rng(seed)
    z = y.copy()
    z[:, t:] = rng.uniform(0, 1000, size=z[:, t:].shape)
    return z


def test_imputation_is_causal():
    t = config.TEST_CUTOFFS[0]
    a = data.impute_causal(Y)[:, :t]
    b = data.impute_causal(_future_corrupted(Y, t))[:, :t]
    assert np.allclose(a, b)
    assert not np.isnan(a).any()


def test_gbm_features_do_not_see_the_future():
    for t in [config.VAL_CUTOFF] + config.TEST_CUTOFFS:
        z = _future_corrupted(Y, t)
        Xa, sa, _ = gbm.build_origin(data.impute_causal(Y), Y, CAL, t)
        Xb, sb, _ = gbm.build_origin(data.impute_causal(z), z, CAL, t)
        assert np.allclose(sa, sb)
        assert np.allclose(np.nan_to_num(Xa, nan=-1), np.nan_to_num(Xb, nan=-1))


def test_gbm_training_targets_precede_cutoff():
    c = config.TRAIN_CUTOFF
    z = _future_corrupted(Y, c)
    Xa, ya, _ = gbm.build_training(data.impute_causal(Y), Y, CAL, c)
    Xb, yb, _ = gbm.build_training(data.impute_causal(z), z, CAL, c)
    assert Xa.shape == Xb.shape and np.allclose(ya, yb)


def test_chronos_inputs_end_at_cutoff():
    t = config.TEST_CUTOFFS[1]
    a = cm.build_inputs(Y, t)
    b = cm.build_inputs(_future_corrupted(Y, t), t)
    for u, v in zip(a, b):
        assert len(u) == t
        assert np.allclose(np.nan_to_num(u.numpy(), nan=-1), np.nan_to_num(v.numpy(), nan=-1))
    d = cm.build_inputs(Y, t, cal=CAL)[0]
    assert len(d["target"]) == t and len(d["future_covariates"]["is_holiday"]) == config.HORIZON


def test_windows_are_forward_in_time_and_disjoint():
    c = [config.VAL_CUTOFF] + config.TEST_CUTOFFS
    assert all(b - a >= config.HORIZON for a, b in zip(c, c[1:]))
    assert config.TEST_CUTOFFS[-1] + config.HORIZON == Y.shape[1]


def test_metrics_on_known_values():
    y = np.array([[[10.0, 20.0, np.nan]]])
    f = np.array([[[12.0, 20.0, 5.0]]])
    s = np.array([[2.0]])
    assert np.isclose(metrics.mase(y, f, s), 0.5)                  # (2/2 + 0)/2, NaN ignored
    nv = metrics.newsvendor(y, f, cu=9, co=1)
    assert np.isclose(nv["cost_rel"], (1 * 2 + 0) / 30)              # over-stock 2 units at cost 1
    assert np.isclose(metrics.pinball(np.array(1.0), np.array(0.0), 0.9), 0.9)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
