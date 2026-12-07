"""Stage 8: robustness of the forecasters to realistic data faults.

Perturbations are applied to the *history* given to each model at every test
origin (the actuals are untouched):
  outage14  : the last 14 days before the origin are unobserved (ATM outage /
              data feed failure right before the planning date)
  spike     : one day in the last week is recorded 5x too high (entry error)
  sparse10  : a random 10 % of history days are unobserved
Reported: median-forecast MASE and its relative change vs. clean inputs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import baselines, config, data, gbm, metrics, store
from src import chronos_models as cm
from src.evaluation import Evaluator, label


def perturb(y, cutoff, kind, rng):
    yp = y.copy()
    if kind == "outage14":
        yp[:, cutoff - 14:cutoff] = np.nan
    elif kind == "spike":
        for i in range(y.shape[0]):
            t = cutoff - 1 - rng.integers(0, 7)
            if not np.isnan(yp[i, t]):
                yp[i, t] *= 5.0
    elif kind == "sparse10":
        m = rng.random((y.shape[0], cutoff)) < 0.10
        yp[:, :cutoff][m] = np.nan
    return yp


def main():
    config.set_seed()
    ev = Evaluator()
    y, dates, cal = ev.y, ev.dates, ev.cal
    H = config.HORIZON
    kinds = ["clean", "outage14", "spike", "sparse10"]

    boosters = None
    if (config.MODELS / "lightgbm_q50.txt").exists():
        boosters = lgb.Booster(model_file=str(config.MODELS / "lightgbm_q50.txt"))
    pipes = {"chronos2_zs": cm.load_pipeline("chronos2")}
    pipes["chronos_bolt_small_zs"] = cm.load_pipeline("chronos_bolt_small")
    for ft in ["chronos_bolt_small_ft", "chronos2_ft"]:   # covariate variant omitted (slow inference)
        if (config.MODELS / ft).exists():
            pipes[ft] = cm.load_pipeline(str(config.MODELS / ft))

    rows = []
    for kind in kinds:
        rng = np.random.default_rng(config.SEED)
        preds = {}
        t0 = time.time()
        for o, c in enumerate(ev.cutoffs):
            yp = y if kind == "clean" else perturb(y, c, kind, rng)
            yp_imp = data.impute_causal(yp[:, :c])
            preds.setdefault("seasonal_naive", []).append(baselines.forecast("seasonal_naive", yp_imp, dates, c)[..., 4])
            preds.setdefault("ets", []).append(baselines.forecast("ets", yp_imp, dates, c)[..., 4])
            if boosters is not None:
                full_imp = np.concatenate([yp_imp, np.zeros((y.shape[0], y.shape[1] - c))], axis=1)
                X, s, _ = gbm.build_origin(full_imp, yp, cal, c, H, True)
                preds.setdefault("lightgbm", []).append(boosters.predict(X).reshape(-1, H) * s[:, None])
            for name, pipe in pipes.items():
                use_cal = cal if name.endswith("_cov") else None
                preds.setdefault(name, []).append(cm.predict(pipe, cm.build_inputs(yp, c, cal=use_cal))[..., 4])
        for name, p in preds.items():
            rows.append({"model": name, "label": label(name), "perturbation": kind,
                         "MASE": metrics.mase(ev.Y, np.stack(p), ev.S)})
        print(f"{kind}: {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    piv = df.pivot(index="label", columns="perturbation", values="MASE")[kinds]
    for k in kinds[1:]:
        piv[f"{k}_change_pct"] = 100 * (piv[k] / piv["clean"] - 1)
    piv.to_csv(config.TABLES / "robustness.csv")
    print(piv.round(3).to_string())
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & Clean MASE & Outage 14d & Spike $\times$5 & 10\% missing \\", r"\midrule"]
    for lab, r in piv.iterrows():
        lines.append(f"{lab} & {r['clean']:.3f} & {r['outage14_change_pct']:+.1f}\\% & "
                     f"{r['spike_change_pct']:+.1f}\\% & {r['sparse10_change_pct']:+.1f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (config.TABLES / "robustness.tex").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
